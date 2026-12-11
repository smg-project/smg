"""
Unit tests for startup sequence logic in smg.

These tests focus on testing the startup sequence logic in isolation,
including router initialization, configuration validation, and startup flow.
"""

import logging
from unittest.mock import MagicMock, patch

import pytest
from smg.launch_router import RouterArgs, _enable_igw_for_runtime_workers, launch_router
from smg.router import Router, policy_from_str

CONTROLLER = "127.0.0.1:30100"
DISCOVERY_REASON = "service discovery is turned on"
CONTROLLER_REASON = "the gateway follows its controller's worker list (--grand-central-address)"


# Local helper mirroring the router logger setup used in production
def setup_logger():
    logger = logging.getLogger("router")
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        formatter = logging.Formatter(
            "[Router (Python)] %(asctime)s - %(levelname)s - %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler = logging.StreamHandler()
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger


from smg.smg_rs import PolicyType


class TestSetupLogger:
    """Test logger setup functionality."""

    def test_setup_logger_returns_logger(self):
        """Test that setup_logger returns a logger instance."""
        logger = setup_logger()

        assert isinstance(logger, logging.Logger)
        assert logger.name == "router"
        assert logger.level == logging.INFO

    def test_setup_logger_has_handler(self):
        """Test that setup_logger configures a handler."""
        logger = setup_logger()

        assert len(logger.handlers) > 0
        handler = logger.handlers[0]
        assert isinstance(handler, logging.StreamHandler)

    def test_setup_logger_has_formatter(self):
        """Test that setup_logger configures a formatter."""
        logger = setup_logger()

        handler = logger.handlers[0]
        formatter = handler.formatter

        assert formatter is not None
        assert "[Router (Python)]" in formatter._fmt

    def test_setup_logger_multiple_calls(self):
        """Test that multiple calls to setup_logger work correctly."""
        logger1 = setup_logger()
        logger2 = setup_logger()

        # Should return the same logger instance
        assert logger1 is logger2


class TestPolicyFromStr:
    """Test policy string to enum conversion in startup context."""

    def test_policy_conversion_in_startup(self):
        """Test policy conversion during startup sequence."""
        # Test all valid policies
        policies = ["random", "round_robin", "cache_aware", "power_of_two", "least_load"]
        expected_enums = [
            PolicyType.Random,
            PolicyType.RoundRobin,
            PolicyType.CacheAware,
            PolicyType.PowerOfTwo,
            PolicyType.LeastLoad,
        ]

        for policy_str, expected_enum in zip(policies, expected_enums):
            result = policy_from_str(policy_str)
            assert result == expected_enum

    def test_invalid_policy_in_startup(self):
        """Test handling of invalid policy during startup."""
        with pytest.raises(KeyError):
            policy_from_str("invalid_policy")


class TestRouterInitialization:
    """Test router initialization logic."""

    def test_router_initialization_basic(self):
        """Test basic router initialization."""
        args = RouterArgs(
            host="127.0.0.1",
            port=30000,
            worker_urls=["http://worker1:8000"],
            policy="cache_aware",
        )

        with patch("smg.launch_router.Router") as router_mod:
            captured_args = {}

            mock_router_instance = MagicMock()

            def fake_from_args(router_args):
                # capture needed fields from RouterArgs
                captured_args.update(
                    dict(
                        host=router_args.host,
                        port=router_args.port,
                        worker_urls=router_args.worker_urls,
                        policy=policy_from_str(router_args.policy),
                    )
                )
                return mock_router_instance

            router_mod.from_args = MagicMock(side_effect=fake_from_args)

            result = launch_router(args)

            # Verify Router.from_args was called and captured fields match
            router_mod.from_args.assert_called_once()
            assert captured_args["host"] == "127.0.0.1"
            assert captured_args["port"] == 30000
            assert captured_args["worker_urls"] == ["http://worker1:8000"]
            assert captured_args["policy"] == PolicyType.CacheAware

            # Verify router.start() was called
            mock_router_instance.start.assert_called_once()

            # Function returns None; ensure start was invoked

    def test_router_initialization_pd_mode(self):
        """Test router initialization in PD mode."""
        args = RouterArgs(
            pd_disaggregation=True,
            prefill_urls=[("http://prefill1:8000", 9000)],
            decode_urls=["http://decode1:8001"],
            policy="power_of_two",
        )

        with patch("smg.launch_router.Router") as router_mod:
            captured_args = {}
            mock_router_instance = MagicMock()

            def fake_from_args(router_args):
                captured_args.update(
                    dict(
                        pd_disaggregation=router_args.pd_disaggregation,
                        prefill_urls=router_args.prefill_urls,
                        decode_urls=router_args.decode_urls,
                        policy=policy_from_str(router_args.policy),
                    )
                )
                return mock_router_instance

            router_mod.from_args = MagicMock(side_effect=fake_from_args)

            result = launch_router(args)

            # Verify Router.from_args was called with PD parameters
            router_mod.from_args.assert_called_once()
            assert captured_args["pd_disaggregation"] is True
            assert captured_args["prefill_urls"] == [("http://prefill1:8000", 9000)]
            assert captured_args["decode_urls"] == ["http://decode1:8001"]
            assert captured_args["policy"] == PolicyType.PowerOfTwo

            # Verify router.start() was called
            mock_router_instance.start.assert_called_once()

            # Function returns None; ensure start was invoked

    def test_router_initialization_with_service_discovery(self):
        """Test router initialization with service discovery."""
        args = RouterArgs(
            service_discovery=True,
            selector={"app": "worker", "env": "prod"},
            service_discovery_port=8080,
            service_discovery_namespace="default",
        )

        with patch("smg.launch_router.Router") as router_mod:
            captured_args = {}
            mock_router_instance = MagicMock()

            def fake_from_args(router_args):
                captured_args.update(
                    dict(
                        service_discovery=router_args.service_discovery,
                        selector=router_args.selector,
                        service_discovery_port=router_args.service_discovery_port,
                        service_discovery_namespace=router_args.service_discovery_namespace,
                        enable_igw=router_args.enable_igw,
                    )
                )
                return mock_router_instance

            router_mod.from_args = MagicMock(side_effect=fake_from_args)

            result = launch_router(args)

            # Verify Router.from_args was called with service discovery parameters
            router_mod.from_args.assert_called_once()
            assert captured_args["service_discovery"] is True
            assert captured_args["selector"] == {"app": "worker", "env": "prod"}
            assert captured_args["service_discovery_port"] == 8080
            assert captured_args["service_discovery_namespace"] == "default"
            assert captured_args["enable_igw"] is True

            # Verify router.start() was called
            mock_router_instance.start.assert_called_once()

            # Function returns None; ensure start was invoked

    @pytest.mark.parametrize("pd_disaggregation,epd_disaggregation", [(True, False), (False, True)])
    def test_disaggregated_service_discovery_enables_igw_without_replacing_mode(
        self, pd_disaggregation, epd_disaggregation
    ):
        """Service discovery enables IGW while preserving PD/EPD flags."""
        args = RouterArgs(
            service_discovery=True,
            pd_disaggregation=pd_disaggregation,
            epd_disaggregation=epd_disaggregation,
            encode_selector={"component": "encoder"},
            prefill_selector={"component": "prefill"},
            decode_selector={"component": "decoder"},
            service_discovery_port=8080,
            service_discovery_namespace="default",
        )

        with patch("smg.launch_router.Router") as router_mod:
            captured_args = {}
            mock_router_instance = MagicMock()

            def fake_from_args(router_args):
                captured_args.update(
                    dict(
                        pd_disaggregation=router_args.pd_disaggregation,
                        epd_disaggregation=router_args.epd_disaggregation,
                        enable_igw=router_args.enable_igw,
                    )
                )
                return mock_router_instance

            router_mod.from_args = MagicMock(side_effect=fake_from_args)

            launch_router(args)

            router_mod.from_args.assert_called_once()
            assert captured_args["pd_disaggregation"] is pd_disaggregation
            assert captured_args["epd_disaggregation"] is epd_disaggregation
            assert captured_args["enable_igw"] is True
            mock_router_instance.start.assert_called_once()

    def test_discovery_provider_kubernetes_enables_igw(self):
        """IGW follows the selected provider, whichever spelling selected it."""
        args = RouterArgs(discovery_provider="kubernetes", selector={"app": "worker"})

        with patch("smg.launch_router.Router") as router_mod:
            captured_args = {}

            def fake_from_args(router_args):
                captured_args["enable_igw"] = router_args.enable_igw
                return MagicMock()

            router_mod.from_args = MagicMock(side_effect=fake_from_args)

            launch_router(args)

        assert captured_args["enable_igw"] is True

    def test_from_args_passes_discovery_provider_as_service_discovery(self):
        """The Rust binding receives Kubernetes discovery by its legacy name."""
        args = RouterArgs(
            discovery_provider="kubernetes",
            selector={"app": "worker"},
            worker_urls=["http://worker:8000"],
        )

        with patch("smg.router._Router") as rust_router:
            Router.from_args(args)

        kwargs = rust_router.call_args.kwargs
        assert kwargs["service_discovery"] is True
        assert "discovery_provider" not in kwargs
        # Discovery supplies the workers, exactly as under --service-discovery.
        assert kwargs["worker_urls"] == []

    def test_from_args_rejects_a_provider_it_cannot_pass(self):
        """A provider accepted on the CLI but not wired through fails loudly.

        Simulates adding a provider to the CLI choices without teaching
        from_args to pass it on: that must not start the router without
        discovery.
        """
        args = RouterArgs(discovery_provider="etcd")

        with (
            patch(
                "smg.router_args.DISCOVERY_PROVIDER_CHOICES",
                ["kubernetes", "file", "slurm", "consul", "etcd"],
            ),
            patch("smg.router._Router") as rust_router,
            pytest.raises(ValueError, match="cannot pass discovery provider 'etcd'"),
        ):
            Router.from_args(args)

        rust_router.assert_not_called()

    def test_from_args_passes_the_file_provider_as_a_discovery_mapping(self):
        """The file provider reaches Rust through the tagged `discovery` mapping."""
        args = RouterArgs(
            discovery_provider="file",
            discovery_file="/run/smg/workers.json",
            worker_urls=["http://worker:8000"],
        )

        with patch("smg.router._Router") as rust_router:
            Router.from_args(args)

        kwargs = rust_router.call_args.kwargs
        assert kwargs["discovery"] == {"provider": "file", "path": "/run/smg/workers.json"}
        assert kwargs["service_discovery"] is False
        assert kwargs["worker_urls"] == []
        for key in ("discovery_provider", "discovery_file"):
            assert key not in kwargs
        # The mapping carries the file provider's interval; the constructor's
        # own interval argument is Kubernetes'.
        assert kwargs["discovery_check_interval_secs"] is None

        args.discovery_check_interval_secs = 5
        with patch("smg.router._Router") as rust_router:
            Router.from_args(args)
        assert rust_router.call_args.kwargs["discovery"]["check_interval_secs"] == 5

    @pytest.mark.parametrize(
        "args, message",
        [
            (RouterArgs(discovery_provider="file"), "needs discovery_file"),
            (RouterArgs(discovery_file="/run/smg/workers.json"), "only to discovery_provider"),
            (RouterArgs(discovery_check_interval_secs=5), "needs a discovery provider"),
            (
                RouterArgs(service_discovery=True, discovery_file="/run/smg/workers.json"),
                "only to discovery_provider",
            ),
        ],
    )
    def test_from_args_rejects_an_incomplete_file_provider(self, args, message):
        """The file flags only configure the file provider, which needs a manifest."""
        with (
            patch("smg.router._Router") as rust_router,
            pytest.raises(ValueError, match=message),
        ):
            Router.from_args(args)

        rust_router.assert_not_called()

    def test_from_args_passes_the_slurm_provider_as_a_discovery_mapping(self):
        """The Slurm provider reaches Rust through the tagged `discovery`
        mapping, with only the settings that were given."""
        args = RouterArgs(
            discovery_provider="slurm",
            slurm_prefill_job_name=["prefill-a", "prefill-b"],
            slurm_decode_job_name=["decode"],
            slurm_port=8000,
            slurm_bootstrap_port=8998,
            slurm_partition="gpu",
            discovery_check_interval_secs=10,
            pd_disaggregation=True,
        )

        with patch("smg.router._Router") as rust_router:
            Router.from_args(args)

        kwargs = rust_router.call_args.kwargs
        assert kwargs["discovery"] == {
            "provider": "slurm",
            "prefill_job_names": ["prefill-a", "prefill-b"],
            "decode_job_names": ["decode"],
            "port": 8000,
            "bootstrap_port": 8998,
            "partition": "gpu",
            "check_interval_secs": 10,
        }
        assert kwargs["service_discovery"] is False
        for key in kwargs:
            assert not key.startswith("slurm_"), key

    @pytest.mark.parametrize(
        "args, message",
        [
            (
                RouterArgs(discovery_provider="slurm", slurm_job_name=["w"]),
                "needs slurm_port",
            ),
            (RouterArgs(slurm_job_name=["w"]), "only to discovery_provider='slurm'"),
            (
                RouterArgs(
                    discovery_provider="file",
                    discovery_file="/run/smg/workers.json",
                    slurm_port=8000,
                ),
                "only to discovery_provider='slurm'",
            ),
        ],
    )
    def test_from_args_rejects_misplaced_slurm_settings(self, args, message):
        """The Slurm flags only configure the Slurm provider, which needs a port."""
        with (
            patch("smg.router._Router") as rust_router,
            pytest.raises(ValueError, match=message),
        ):
            Router.from_args(args)

        rust_router.assert_not_called()

    def test_from_args_passes_the_consul_provider_as_a_discovery_mapping(self):
        """The Consul provider reaches Rust through the tagged `discovery`
        mapping, with only the settings that were given."""
        args = RouterArgs(
            discovery_provider="consul",
            consul_service="smg-worker",
            consul_datacenter="dc2",
            discovery_check_interval_secs=10,
            pd_disaggregation=True,
        )

        with patch("smg.router._Router") as rust_router:
            Router.from_args(args)

        kwargs = rust_router.call_args.kwargs
        assert kwargs["discovery"] == {
            "provider": "consul",
            "service": "smg-worker",
            "datacenter": "dc2",
            "check_interval_secs": 10,
        }
        assert kwargs["service_discovery"] is False
        for key in kwargs:
            assert not key.startswith("consul_"), key

    def test_from_args_passes_explicitly_empty_settings_on_for_rejection(self):
        """An empty string is a value given, not an unset field: it reaches
        Rust, whose validation refuses it, instead of falling back to a
        default such as the agent's own datacenter."""
        from smg.router import _discovery_arguments

        consul = _discovery_arguments(
            RouterArgs(
                discovery_provider="consul",
                consul_service="smg-worker",
                consul_address="",
                consul_datacenter="",
            )
        )
        assert consul["discovery"] == {
            "provider": "consul",
            "service": "smg-worker",
            "address": "",
            "datacenter": "",
        }
        slurm = _discovery_arguments(
            RouterArgs(
                discovery_provider="slurm",
                slurm_job_name=["w"],
                slurm_port=8000,
                slurm_user="",
            )
        )
        assert slurm["discovery"]["user"] == ""
        # An empty one given to another provider is misplaced, as any value.
        with pytest.raises(ValueError, match="only to discovery_provider='consul'"):
            _discovery_arguments(
                RouterArgs(
                    discovery_provider="file",
                    discovery_file="/run/smg/workers.json",
                    consul_datacenter="",
                )
            )

    @pytest.mark.parametrize(
        "args, message",
        [
            (RouterArgs(discovery_provider="consul"), "needs consul_service"),
            (RouterArgs(consul_service="smg-worker"), "only to discovery_provider='consul'"),
            (
                RouterArgs(
                    discovery_provider="slurm",
                    slurm_job_name=["w"],
                    slurm_port=8000,
                    consul_address="http://consul:8500",
                ),
                "only to discovery_provider='consul'",
            ),
        ],
    )
    def test_from_args_rejects_misplaced_consul_settings(self, args, message):
        """The Consul flags only configure the Consul provider, which needs a
        service."""
        with (
            patch("smg.router._Router") as rust_router,
            pytest.raises(ValueError, match=message),
        ):
            Router.from_args(args)

        rust_router.assert_not_called()

    def test_every_discovery_field_is_routed(self):
        """A discovery field missing from from_args' table would reach _Router
        as an argument it does not take."""
        import dataclasses

        from smg.router import _DISCOVERY_FIELDS

        fields = {f.name for f in dataclasses.fields(RouterArgs)}
        discovery = {f for f in fields if f.startswith(("slurm_", "consul_", "discovery_"))}
        assert discovery == set(_DISCOVERY_FIELDS)

    @pytest.mark.parametrize(
        "selection",
        [{"service_discovery": True}, {"discovery_provider": "kubernetes"}],
    )
    def test_from_args_passes_the_kubernetes_interval(self, selection):
        """Kubernetes discovery takes the interval too, beside service_discovery."""
        args = RouterArgs(**selection, discovery_check_interval_secs=15)

        with patch("smg.router._Router") as rust_router:
            Router.from_args(args)

        kwargs = rust_router.call_args.kwargs
        assert kwargs["service_discovery"] is True
        assert kwargs["discovery_check_interval_secs"] == 15
        assert "discovery" not in kwargs

        with patch("smg.router._Router") as rust_router:
            Router.from_args(RouterArgs(**selection))
        assert rust_router.call_args.kwargs["discovery_check_interval_secs"] is None

    def test_discovery_provider_file_enables_igw(self):
        """IGW follows the file provider the same way it follows Kubernetes."""
        args = RouterArgs(discovery_provider="file", discovery_file="/run/smg/workers.json")

        with patch("smg.launch_router.Router") as router_mod:
            captured_args = {}

            def fake_from_args(router_args):
                captured_args["enable_igw"] = router_args.enable_igw
                return MagicMock()

            router_mod.from_args = MagicMock(side_effect=fake_from_args)

            launch_router(args)

        assert captured_args["enable_igw"] is True

    @pytest.mark.parametrize(
        "selection,reason",
        [
            (dict(service_discovery=True), DISCOVERY_REASON),
            (dict(discovery_provider="file", discovery_file="/w.json"), DISCOVERY_REASON),
            (dict(grand_central_address=CONTROLLER), CONTROLLER_REASON),
            (dict(grand_central_address=CONTROLLER, backend="vllm"), CONTROLLER_REASON),
            (dict(grand_central_address=CONTROLLER, enable_igw=True), None),
            (
                dict(grand_central_address=CONTROLLER, epd_disaggregation=True, backend="sglang"),
                None,
            ),
            (
                dict(grand_central_address=CONTROLLER, epd_disaggregation=True, backend="SGLang"),
                None,
            ),
            (dict(service_discovery=True, epd_disaggregation=True, backend="SGLang"), None),
            (dict(grand_central_address=CONTROLLER, backend="openai"), None),
            (dict(grand_central_address=CONTROLLER, backend="Anthropic"), None),
            (dict(grand_central_address=CONTROLLER, backend="gemini"), None),
            (dict(), None),
        ],
    )
    def test_igw_turns_on_by_itself_only_where_no_router_was_chosen(self, selection, reason):
        """Each selection's reason for turning IGW on, None where it stays as given."""
        args = RouterArgs(**selection)
        igw_before = args.enable_igw

        assert _enable_igw_for_runtime_workers(args) == reason
        assert args.enable_igw is (igw_before or reason is not None)

    def test_launch_under_a_controller_mounts_every_router_family(self, caplog):
        """The launch under a controller hands the router IGW and logs why."""
        args = RouterArgs(grand_central="on", grand_central_address=CONTROLLER)

        with patch("smg.launch_router.Router") as router_mod, caplog.at_level(logging.INFO):
            launch_router(args)

        (launched,) = router_mod.from_args.call_args.args
        assert launched.enable_igw is True
        assert f"IGW mode automatically enabled because {CONTROLLER_REASON}" in caplog.messages

    def test_router_initialization_with_retry_config(self):
        """Test router initialization with retry configuration."""
        args = RouterArgs(
            retry_max_retries=3,
            retry_initial_backoff_ms=100,
            retry_max_backoff_ms=10000,
            retry_backoff_multiplier=2.0,
            retry_jitter_factor=0.1,
            disable_retries=False,
        )

        with patch("smg.launch_router.Router") as router_mod:
            captured_args = {}
            mock_router_instance = MagicMock()

            def fake_from_args(router_args):
                captured_args.update(
                    dict(
                        retry_max_retries=router_args.retry_max_retries,
                        retry_initial_backoff_ms=router_args.retry_initial_backoff_ms,
                        retry_max_backoff_ms=router_args.retry_max_backoff_ms,
                        retry_backoff_multiplier=router_args.retry_backoff_multiplier,
                        retry_jitter_factor=router_args.retry_jitter_factor,
                        disable_retries=router_args.disable_retries,
                    )
                )
                return mock_router_instance

            router_mod.from_args = MagicMock(side_effect=fake_from_args)

            result = launch_router(args)

            # Verify router was created with retry parameters
            router_mod.from_args.assert_called_once()
            assert captured_args["retry_max_retries"] == 3
            assert captured_args["retry_initial_backoff_ms"] == 100
            assert captured_args["retry_max_backoff_ms"] == 10000
            assert captured_args["retry_backoff_multiplier"] == 2.0
            assert captured_args["retry_jitter_factor"] == 0.1
            assert captured_args["disable_retries"] is False

            # Verify router.start() was called
            mock_router_instance.start.assert_called_once()

            # Function returns None; ensure start was invoked

    def test_router_initialization_with_circuit_breaker_config(self):
        """Test router initialization with circuit breaker configuration."""
        args = RouterArgs(
            cb_failure_threshold=5,
            cb_success_threshold=2,
            cb_timeout_duration_secs=30,
            cb_window_duration_secs=60,
            disable_circuit_breaker=False,
        )

        with patch("smg.launch_router.Router") as router_mod:
            captured_args = {}
            mock_router_instance = MagicMock()

            def fake_from_args(router_args):
                captured_args.update(
                    dict(
                        cb_failure_threshold=router_args.cb_failure_threshold,
                        cb_success_threshold=router_args.cb_success_threshold,
                        cb_timeout_duration_secs=router_args.cb_timeout_duration_secs,
                        cb_window_duration_secs=router_args.cb_window_duration_secs,
                        disable_circuit_breaker=router_args.disable_circuit_breaker,
                    )
                )
                return mock_router_instance

            router_mod.from_args = MagicMock(side_effect=fake_from_args)

            result = launch_router(args)

            # Verify router was created with circuit breaker parameters
            router_mod.from_args.assert_called_once()
            assert captured_args["cb_failure_threshold"] == 5
            assert captured_args["cb_success_threshold"] == 2
            assert captured_args["cb_timeout_duration_secs"] == 30
            assert captured_args["cb_window_duration_secs"] == 60
            assert captured_args["disable_circuit_breaker"] is False

            # Verify router.start() was called
            mock_router_instance.start.assert_called_once()

            # Function returns None; ensure start was invoked

    def test_router_initialization_with_rate_limiting_config(self):
        """Test router initialization with rate limiting configuration."""
        args = RouterArgs(
            max_concurrent_requests=512,
            queue_size=200,
            queue_timeout_secs=120,
            rate_limit_tokens_per_second=100,
        )

        with patch("smg.launch_router.Router") as router_mod:
            captured_args = {}
            mock_router_instance = MagicMock()

            def fake_from_args(router_args):
                captured_args.update(
                    dict(
                        max_concurrent_requests=router_args.max_concurrent_requests,
                        queue_size=router_args.queue_size,
                        queue_timeout_secs=router_args.queue_timeout_secs,
                        rate_limit_tokens_per_second=router_args.rate_limit_tokens_per_second,
                    )
                )
                return mock_router_instance

            router_mod.from_args = MagicMock(side_effect=fake_from_args)

            result = launch_router(args)

            # Verify router was created with rate limiting parameters
            router_mod.from_args.assert_called_once()
            assert captured_args["max_concurrent_requests"] == 512
            assert captured_args["queue_size"] == 200
            assert captured_args["queue_timeout_secs"] == 120
            assert captured_args["rate_limit_tokens_per_second"] == 100

            # Verify router.start() was called
            mock_router_instance.start.assert_called_once()

            # Function returns None; ensure start was invoked

    def test_router_initialization_with_health_check_config(self):
        """Test router initialization with health check configuration."""
        args = RouterArgs(
            health_failure_threshold=2,
            health_success_threshold=1,
            health_check_timeout_secs=3,
            health_check_interval_secs=30,
            health_check_endpoint="/healthz",
        )

        with patch("smg.launch_router.Router") as router_mod:
            captured_args = {}
            mock_router_instance = MagicMock()

            def fake_from_args(router_args):
                captured_args.update(
                    dict(
                        health_failure_threshold=router_args.health_failure_threshold,
                        health_success_threshold=router_args.health_success_threshold,
                        health_check_timeout_secs=router_args.health_check_timeout_secs,
                        health_check_interval_secs=router_args.health_check_interval_secs,
                        health_check_endpoint=router_args.health_check_endpoint,
                    )
                )
                return mock_router_instance

            router_mod.from_args = MagicMock(side_effect=fake_from_args)

            result = launch_router(args)

            # Verify router was created with health check parameters
            router_mod.from_args.assert_called_once()
            assert captured_args["health_failure_threshold"] == 2
            assert captured_args["health_success_threshold"] == 1
            assert captured_args["health_check_timeout_secs"] == 3
            assert captured_args["health_check_interval_secs"] == 30
            assert captured_args["health_check_endpoint"] == "/healthz"

            # Verify router.start() was called
            mock_router_instance.start.assert_called_once()

            # Function returns None; ensure start was invoked

    def test_router_initialization_with_prometheus_config(self):
        """Test router initialization with Prometheus configuration."""
        args = RouterArgs(prometheus_port=29000, prometheus_host="127.0.0.1")

        with patch("smg.launch_router.Router") as router_mod:
            captured_args = {}
            mock_router_instance = MagicMock()

            def fake_from_args(router_args):
                captured_args.update(
                    dict(
                        prometheus_port=router_args.prometheus_port,
                        prometheus_host=router_args.prometheus_host,
                    )
                )
                return mock_router_instance

            router_mod.from_args = MagicMock(side_effect=fake_from_args)

            result = launch_router(args)

            # Verify router was created with Prometheus parameters
            router_mod.from_args.assert_called_once()
            assert captured_args["prometheus_port"] == 29000
            assert captured_args["prometheus_host"] == "127.0.0.1"

            # Verify router.start() was called
            mock_router_instance.start.assert_called_once()

            # Function returns None; ensure start was invoked

    def test_router_initialization_with_cors_config(self):
        """Test router initialization with CORS configuration."""
        args = RouterArgs(cors_allowed_origins=["http://localhost:3000", "https://example.com"])

        with patch("smg.launch_router.Router") as router_mod:
            captured_args = {}
            mock_router_instance = MagicMock()

            def fake_from_args(router_args):
                captured_args.update(dict(cors_allowed_origins=router_args.cors_allowed_origins))
                return mock_router_instance

            router_mod.from_args = MagicMock(side_effect=fake_from_args)

            result = launch_router(args)

            # Verify router was created with CORS parameters
            router_mod.from_args.assert_called_once()
            assert captured_args["cors_allowed_origins"] == [
                "http://localhost:3000",
                "https://example.com",
            ]

            # Verify router.start() was called
            mock_router_instance.start.assert_called_once()

            # Function returns None; ensure start was invoked

    def test_router_initialization_with_tokenizer_config(self):
        """Test router initialization with tokenizer configuration."""
        # Note: model_path and tokenizer_path are not available in current RouterArgs
        pytest.skip("Tokenizer configuration not available in current implementation")


class TestStartupValidation:
    """Test startup validation logic."""

    def test_pd_mode_validation_during_startup(self):
        """Test PD mode validation during startup."""
        # PD mode without URLs is now allowed (URLs are optional)
        args = RouterArgs(
            pd_disaggregation=True,
            prefill_urls=[],
            decode_urls=[],
            service_discovery=False,
        )

        # Should not raise validation error - URLs are now optional
        with patch("smg.launch_router.Router") as router_mod:
            mock_router_instance = MagicMock()
            router_mod.from_args = MagicMock(return_value=mock_router_instance)

            # This should succeed without raising an error
            launch_router(args)
            router_mod.from_args.assert_called_once()

    def test_pd_mode_with_service_discovery_validation(self):
        """Test PD mode with service discovery validation during startup."""
        args = RouterArgs(
            pd_disaggregation=True,
            prefill_urls=[],
            decode_urls=[],
            service_discovery=True,
        )

        # Should not raise validation error
        with patch("smg.launch_router.Router") as router_mod:
            mock_router_instance = MagicMock()

            router_mod.from_args = MagicMock(return_value=mock_router_instance)

            result = launch_router(args)

            # Should create router instance
            router_mod.from_args.assert_called_once()

    def test_policy_warning_during_startup(self):
        """Test policy warning during startup in PD mode."""
        args = RouterArgs(
            pd_disaggregation=True,
            prefill_urls=[("http://prefill1:8000", None)],
            decode_urls=["http://decode1:8001"],
            policy="cache_aware",
            prefill_policy="power_of_two",
            decode_policy="round_robin",
        )

        with patch("smg.launch_router.Router") as router_mod:
            mock_router_instance = MagicMock()
            router_mod.from_args = MagicMock(return_value=mock_router_instance)

            # The policy messages are emitted by router_args logger
            with patch("smg.router_args.logger") as mock_logger:
                result = launch_router(args)

                # Should log warning about policy usage
                mock_logger.warning.assert_called_once()
                warning_call = mock_logger.warning.call_args[0][0]
                assert "Both --prefill-policy and --decode-policy are specified" in warning_call

                # Should create router instance
                router_mod.from_args.assert_called_once()

    def test_policy_info_during_startup(self):
        """Test policy info logging during startup in PD mode."""
        # Test with only prefill policy specified
        args = RouterArgs(
            pd_disaggregation=True,
            prefill_urls=[("http://prefill1:8000", None)],
            decode_urls=["http://decode1:8001"],
            policy="cache_aware",
            prefill_policy="power_of_two",
            decode_policy=None,
        )

        with patch("smg.launch_router.Router") as router_mod:
            mock_router_instance = MagicMock()
            router_mod.from_args = MagicMock(return_value=mock_router_instance)

            # The policy messages are emitted by router_args logger
            with patch("smg.router_args.logger") as mock_logger:
                result = launch_router(args)

                # Should log info about policy usage
                mock_logger.info.assert_called_once()
                info_call = mock_logger.info.call_args[0][0]
                assert "Using --prefill-policy 'power_of_two'" in info_call
                assert "and --policy 'cache_aware'" in info_call

                # Should create router instance
                router_mod.from_args.assert_called_once()

    def test_policy_info_decode_only_during_startup(self):
        """Test policy info logging during startup with only decode policy specified."""
        args = RouterArgs(
            pd_disaggregation=True,
            prefill_urls=[("http://prefill1:8000", None)],
            decode_urls=["http://decode1:8001"],
            policy="cache_aware",
            prefill_policy=None,
            decode_policy="round_robin",
        )

        with patch("smg.launch_router.Router") as router_mod:
            mock_router_instance = MagicMock()
            router_mod.from_args = MagicMock(return_value=mock_router_instance)

            # The policy messages are emitted by router_args logger
            with patch("smg.router_args.logger") as mock_logger:
                result = launch_router(args)

                # Should log info about policy usage
                mock_logger.info.assert_called_once()
                info_call = mock_logger.info.call_args[0][0]
                assert "Using --policy 'cache_aware'" in info_call
                assert "and --decode-policy 'round_robin'" in info_call

                # Should create router instance
                router_mod.from_args.assert_called_once()


class TestStartupErrorHandling:
    """Test startup error handling logic."""

    def test_router_creation_error_handling(self):
        """Test error handling when router creation fails."""
        args = RouterArgs(host="127.0.0.1", port=30000, worker_urls=["http://worker1:8000"])

        with patch("smg.launch_router.Router") as router_mod:
            # Simulate router creation failure in from_args
            router_mod.from_args = MagicMock(side_effect=Exception("Router creation failed"))

            with patch("smg.launch_router.logger") as mock_logger:
                with pytest.raises(Exception, match="Router creation failed"):
                    launch_router(args)

                # Should log error
                mock_logger.error.assert_called_once()
                error_call = mock_logger.error.call_args[0][0]
                assert "Error starting router: Router creation failed" in error_call

    def test_router_start_error_handling(self):
        """Test error handling when router start fails."""
        args = RouterArgs(host="127.0.0.1", port=30000, worker_urls=["http://worker1:8000"])

        with patch("smg.launch_router.Router") as router_mod:
            mock_router_instance = MagicMock()
            router_mod.from_args = MagicMock(return_value=mock_router_instance)

            # Simulate router start failure
            mock_router_instance.start.side_effect = Exception("Router start failed")

            with patch("smg.launch_router.logger") as mock_logger:
                with pytest.raises(Exception, match="Router start failed"):
                    launch_router(args)

                # Should log error
                mock_logger.error.assert_called_once()
                error_call = mock_logger.error.call_args[0][0]
                assert "Error starting router: Router start failed" in error_call


# --- Added unit tests for Router wrapper helpers ---


def test_router_defaults_and_start(monkeypatch):
    """Router wrapper: defaults normalization and start() call.

    Mocks the Rust-backed _Router to avoid native deps.
    """
    from smg import router as router_mod

    captured = {}

    class FakeRouter:
        def __init__(self, **kwargs):
            captured.update(kwargs)

        def start(self):
            captured["started"] = True

    monkeypatch.setattr(router_mod, "_Router", FakeRouter, raising=True)

    from smg.router_args import RouterArgs as _RouterArgs

    Router = router_mod.Router
    args = _RouterArgs(
        worker_urls=["http://w1:8000"],
        policy="round_robin",
        selector=None,
        prefill_selector=None,
        decode_selector=None,
        cors_allowed_origins=None,
        prefill_max_inflight_requests_per_worker=7,
        prefill_queue_size=13,
        prefill_queue_timeout_secs=17,
    )

    r = Router.from_args(args)

    # Defaults preserved/normalized by Router.from_args
    assert captured["selector"] is None
    assert captured["prefill_selector"] is None
    assert captured["decode_selector"] is None
    assert captured["cors_allowed_origins"] is None
    assert captured["worker_urls"] == ["http://w1:8000"]
    assert captured["prefill_max_inflight_requests_per_worker"] == 7
    assert captured["prefill_queue_size"] == 13
    assert captured["prefill_queue_timeout_secs"] == 17
    from smg.smg_rs import PolicyType

    assert captured["policy"] == PolicyType.RoundRobin

    r.start()
    assert captured.get("started") is True


class TestStartupFlow:
    """Test complete startup flow."""

    def test_complete_startup_flow_basic(self):
        """Test complete startup flow for basic configuration."""
        args = RouterArgs(
            host="127.0.0.1",
            port=30000,
            worker_urls=["http://worker1:8000", "http://worker2:8000"],
            policy="cache_aware",
            cache_threshold=0.5,
            balance_abs_threshold=32,
            balance_rel_threshold=1.5,
        )

        with patch("smg.launch_router.Router") as router_mod:
            mock_router_instance = MagicMock()
            router_mod.from_args = MagicMock(return_value=mock_router_instance)

            result = launch_router(args)

            # Verify complete flow
            router_mod.from_args.assert_called_once()
            mock_router_instance.start.assert_called_once()

    def test_complete_startup_flow_pd_mode(self):
        """Test complete startup flow for PD mode configuration."""
        args = RouterArgs(
            pd_disaggregation=True,
            prefill_urls=[
                ("http://prefill1:8000", 9000),
                ("http://prefill2:8000", None),
            ],
            decode_urls=["http://decode1:8001", "http://decode2:8001"],
            policy="power_of_two",
            prefill_policy="cache_aware",
            decode_policy="round_robin",
        )

        with patch("smg.launch_router.Router") as router_mod:
            mock_router_instance = MagicMock()
            router_mod.from_args = MagicMock(return_value=mock_router_instance)

            with patch("smg.router_args.logger") as mock_logger:
                result = launch_router(args)

                # Verify complete flow
                router_mod.from_args.assert_called_once()
                mock_router_instance.start.assert_called_once()

                # Verify policy warning was logged
                mock_logger.warning.assert_called_once()

    def test_complete_startup_flow_with_all_features(self):
        """Test complete startup flow with all features enabled."""
        args = RouterArgs(
            host="0.0.0.0",
            port=30001,
            worker_urls=["http://worker1:8000"],
            policy="round_robin",
            service_discovery=True,
            selector={"app": "worker"},
            service_discovery_port=8080,
            service_discovery_namespace="default",
            dp_aware=True,
            api_key="test-key",
            log_dir="/tmp/logs",
            log_level="debug",
            prometheus_port=29000,
            prometheus_host="0.0.0.0",
            request_id_headers=["x-request-id", "x-trace-id"],
            storage_context_headers={"x-tenant-id": "tenant_id"},
            request_timeout_secs=1200,
            grpc_request_timeout_secs=30,
            max_concurrent_requests=512,
            queue_size=200,
            queue_timeout_secs=120,
            rate_limit_tokens_per_second=100,
            cors_allowed_origins=["http://localhost:3000"],
            retry_max_retries=3,
            retry_initial_backoff_ms=100,
            retry_max_backoff_ms=10000,
            retry_backoff_multiplier=2.0,
            retry_jitter_factor=0.1,
            cb_failure_threshold=5,
            cb_success_threshold=2,
            cb_timeout_duration_secs=30,
            cb_window_duration_secs=60,
            health_failure_threshold=2,
            health_success_threshold=1,
            health_check_timeout_secs=3,
            health_check_interval_secs=30,
            health_check_endpoint="/healthz",
        )

        with patch("smg.launch_router.Router") as router_mod:
            captured_args = {}
            mock_router_instance = MagicMock()

            def fake_from_args(router_args):
                captured_args.update(
                    dict(
                        host=router_args.host,
                        port=router_args.port,
                        worker_urls=router_args.worker_urls,
                        policy=policy_from_str(router_args.policy),
                        service_discovery=router_args.service_discovery,
                        selector=router_args.selector,
                        service_discovery_port=router_args.service_discovery_port,
                        service_discovery_namespace=router_args.service_discovery_namespace,
                        dp_aware=router_args.dp_aware,
                        api_key=router_args.api_key,
                        log_dir=router_args.log_dir,
                        log_level=router_args.log_level,
                        prometheus_port=router_args.prometheus_port,
                        prometheus_host=router_args.prometheus_host,
                        request_id_headers=router_args.request_id_headers,
                        storage_context_headers=router_args.storage_context_headers,
                        request_timeout_secs=router_args.request_timeout_secs,
                        grpc_request_timeout_secs=router_args.grpc_request_timeout_secs,
                        max_concurrent_requests=router_args.max_concurrent_requests,
                        queue_size=router_args.queue_size,
                        queue_timeout_secs=router_args.queue_timeout_secs,
                        rate_limit_tokens_per_second=router_args.rate_limit_tokens_per_second,
                        cors_allowed_origins=router_args.cors_allowed_origins,
                        retry_max_retries=router_args.retry_max_retries,
                        retry_initial_backoff_ms=router_args.retry_initial_backoff_ms,
                        retry_max_backoff_ms=router_args.retry_max_backoff_ms,
                        retry_backoff_multiplier=router_args.retry_backoff_multiplier,
                        retry_jitter_factor=router_args.retry_jitter_factor,
                        cb_failure_threshold=router_args.cb_failure_threshold,
                        cb_success_threshold=router_args.cb_success_threshold,
                        cb_timeout_duration_secs=router_args.cb_timeout_duration_secs,
                        cb_window_duration_secs=router_args.cb_window_duration_secs,
                        health_failure_threshold=router_args.health_failure_threshold,
                        health_success_threshold=router_args.health_success_threshold,
                        health_check_timeout_secs=router_args.health_check_timeout_secs,
                        health_check_interval_secs=router_args.health_check_interval_secs,
                        health_check_endpoint=router_args.health_check_endpoint,
                    )
                )
                return mock_router_instance

            router_mod.from_args = MagicMock(side_effect=fake_from_args)

            result = launch_router(args)

            # Verify complete flow
            router_mod.from_args.assert_called_once()
            mock_router_instance.start.assert_called_once()

            # Verify key parameters were propagated into RouterArgs
            assert captured_args["host"] == "0.0.0.0"
            assert captured_args["port"] == 30001
            assert captured_args["worker_urls"] == ["http://worker1:8000"]
            assert captured_args["policy"] == PolicyType.RoundRobin
            assert captured_args["service_discovery"] is True
            assert captured_args["selector"] == {"app": "worker"}
            assert captured_args["service_discovery_port"] == 8080
            assert captured_args["service_discovery_namespace"] == "default"
            assert captured_args["dp_aware"] is True
            assert captured_args["api_key"] == "test-key"
            assert captured_args["log_dir"] == "/tmp/logs"
            assert captured_args["log_level"] == "debug"
            assert captured_args["prometheus_port"] == 29000
            assert captured_args["prometheus_host"] == "0.0.0.0"
            assert captured_args["request_id_headers"] == ["x-request-id", "x-trace-id"]
            assert captured_args["storage_context_headers"] == {"x-tenant-id": "tenant_id"}
            assert captured_args["request_timeout_secs"] == 1200
            assert captured_args["grpc_request_timeout_secs"] == 30
            assert captured_args["max_concurrent_requests"] == 512
            assert captured_args["queue_size"] == 200
            assert captured_args["queue_timeout_secs"] == 120
            assert captured_args["rate_limit_tokens_per_second"] == 100
            assert captured_args["cors_allowed_origins"] == ["http://localhost:3000"]
            assert captured_args["retry_max_retries"] == 3
            assert captured_args["retry_initial_backoff_ms"] == 100
            assert captured_args["retry_max_backoff_ms"] == 10000
            assert captured_args["retry_backoff_multiplier"] == 2.0
            assert captured_args["retry_jitter_factor"] == 0.1
            assert captured_args["cb_failure_threshold"] == 5
            assert captured_args["cb_success_threshold"] == 2
            assert captured_args["cb_timeout_duration_secs"] == 30
            assert captured_args["cb_window_duration_secs"] == 60
            assert captured_args["health_failure_threshold"] == 2
            assert captured_args["health_success_threshold"] == 1
            assert captured_args["health_check_timeout_secs"] == 3
            assert captured_args["health_check_interval_secs"] == 30
            assert captured_args["health_check_endpoint"] == "/healthz"
