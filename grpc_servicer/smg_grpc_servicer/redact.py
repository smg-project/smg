"""Credential redaction for the server args a servicer reports in ``GetServerInfo``.

A servicer that reports its engine's server args whole runs their serialized form
through :func:`redact_secrets` in both launchers (Python and Rust). A credential among
them, such as the in-engine RL control key (``rl_control_api_key``) or a token such as
``hf_token``, must never reach the gateway.
"""

from __future__ import annotations

from typing import Any

SECRET_FRAGMENTS = ("api_key", "secret", "password")


def is_secret_key(key: str) -> bool:
    """Whether a server-args key names a credential that must not leave the engine."""
    lowered = key.lower()
    return (
        lowered == "token"
        or lowered.endswith("_token")
        or any(fragment in lowered for fragment in SECRET_FRAGMENTS)
    )


def redact_secrets(value: Any) -> Any:
    """Drop credential-looking keys at every level of a JSON-shaped value.

    Runs on the serialized form (dicts and lists), so a secret inside a nested
    sub-config, or inside a list of them, goes too.
    """
    if isinstance(value, dict):
        return {k: redact_secrets(v) for k, v in value.items() if not is_secret_key(str(k))}
    if isinstance(value, list):
        return [redact_secrets(v) for v in value]
    return value
