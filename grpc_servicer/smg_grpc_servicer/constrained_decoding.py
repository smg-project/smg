"""The ``constrained_decoding_start`` and ``engine_reasoning_parser`` labels: where
an engine starts applying a request's grammar on a prompt that ends inside the
model's thinking block, and the reasoning parser it runs, advertised through
``GetServerInfo`` for the Router to shape a forced tool call's grammar by. An
engine that holds a grammar back until its reasoning parser has seen the
thought's end needs the bare calls, so the call is forced right there, as under
the engine's own server; an engine that applies the grammar from the first
generated token needs the thought and then the calls, so the call is not forced
into the thought. The Router cannot tell the two apart from the outside, so the
servicer that knows its engine says which.

The ``grammar_backend`` key beside them: the grammar backend the engine runs,
as its server arguments resolve it, so the Rust servicer refuses a constraint
that backend cannot enforce before the engine (every kind under ``none``, a kind
the backend does not compile, a JSON-schema feature xgrammar drops), the same
refusal the vLLM path gives.

The ``structural_tag_vocabulary`` key beside them: ``older`` when the xgrammar
installed beside the engine predates 0.1.34 (0.1.33 added ``optional``,
``plus``, ``star`` and ``token``, and 0.1.34 is the first release that also
takes an unlimited element before the end of a sequence) and so refuses a tag
that carries one at compile time, ``xgrammar-0.2.7`` from that release on under
a backend known to run it (the label is a floor, not the installed version);
the Router spells an ``older`` worker's structural tags without ``optional``,
``plus``, ``star`` or words after an unlimited element (a ``token`` node stays
as derived, so a table that writes single-token markers still meets the older
compiler's refusal). Read off the distribution's metadata, never by importing
xgrammar: once at start-up by the Rust launchers, at each ``GetServerInfo`` by
the Python servicers.

Engine-free at import: the readers take the parsed server arguments. The vLLM
servicers read the same facts off their engine's structured-outputs config
(``smg_grpc_servicer.vllm.model_info``) into two fields of their own proto; the
SGLang and TokenSpeed servicers carry them as ``server_args`` keys, where the
Router reads their other labels.
"""

from __future__ import annotations

import functools
import importlib.metadata
import json
import logging
import re
from collections.abc import Callable
from typing import Any

logger = logging.getLogger(__name__)

# The `server_args` keys (SGLang, TokenSpeed) and the `GetServerInfo` fields
# (vLLM) the Router reads the labels from. The parser rides under a name of its
# own: `reasoning_parser` is the per-model parser override the Router reads off
# a worker's labels and validates against its own registry at registration, and
# the engines' parser names are the engines'.
ENGINE_REASONING_PARSER_KEY = "engine_reasoning_parser"
CONSTRAINED_DECODING_START_KEY = "constrained_decoding_start"

# The label's values.
CONSTRAINED_DECODING_AFTER_REASONING = "after_reasoning"
CONSTRAINED_DECODING_FIRST_TOKEN = "first_token"

# The `server_args` key (SGLang, TokenSpeed) the Rust servicer reads the
# engine's grammar backend from: the engine's own argument name, carrying the
# value the engine resolved rather than the raw argument.
GRAMMAR_BACKEND_KEY = "grammar_backend"
# The engines' spelling of no grammar backend at all.
GRAMMAR_BACKEND_NONE = "none"
# What SGLang runs when `--grammar-backend` is not given.
SGLANG_DEFAULT_GRAMMAR_BACKEND = "xgrammar"

# The `server_args` key (SGLang, TokenSpeed) and the `GetServerInfo` field
# (vLLM, TensorRT-LLM) naming the vocabulary of structural-tag nodes the
# engine's grammar compiler takes, and its values: `older` for an xgrammar
# below 0.1.34 (the Router's older spelling leaves out `optional`, `plus`,
# `star` and words after an unlimited element; a `token` node stays as
# derived), `xgrammar-0.2.7` from that release on under a backend known to
# run it. Absent otherwise.
STRUCTURAL_TAG_VOCABULARY_KEY = "structural_tag_vocabulary"
STRUCTURAL_TAG_VOCABULARY_OLDER = "older"
STRUCTURAL_TAG_VOCABULARY_XGRAMMAR_0_2_7 = "xgrammar-0.2.7"
# The first xgrammar release whose structural tags take every form the Router
# writes: 0.1.33 added optional, plus, star and token, and 0.1.34 is the first
# release that also accepts an unlimited element before the end of a sequence.
XGRAMMAR_CURRENT_VOCABULARY_SINCE = (0, 1, 34)
# The release `xgrammar-0.2.7` names. Earlier ones misread some tables' tags for a strict tool under
# `auto`: 0.1.33 refuses a list inside a sequence, and 0.2.5.post1 ends a `glm_xml` value early.
XGRAMMAR_STRICT_UNDER_AUTO_SINCE = (0, 2, 7)
# The resolved grammar backends xgrammar's vocabulary applies to: xgrammar by
# name, vLLM's `auto` (xgrammar where the servicer pins it), and a backend the
# launcher could not resolve (the engines default to xgrammar where one runs).
_XGRAMMAR_BACKENDS = ("xgrammar", "auto", "")

# A server-args attribute that is not there at all, as opposed to one set to
# None or "".
_UNKNOWN = object()


def _resolved_argument(server_args: Any, name: str) -> Any:
    """The value the engine runs for argument ``name``: the last value its
    argument resolution declared for it (SGLang keeps an argument as typed and
    records what its resolution hooks decided, ``--reasoning-parser auto`` to a
    name or None by template detection, an unset ``--grammar-backend`` to the
    default, in ``_resolved_overrides``, last writer wins, which is how its own
    serving view reads them), else the raw argument; ``_UNKNOWN`` when the
    server arguments have no such field."""
    for _source, declared in reversed(getattr(server_args, "_resolved_overrides", None) or ()):
        if name in declared:
            return declared[name]
    return getattr(server_args, name, _UNKNOWN)


def _resolved_reasoning_parser(server_args: Any) -> Any:
    """The reasoning parser the engine runs (:func:`_resolved_argument`)."""
    return _resolved_argument(server_args, "reasoning_parser")


def engine_reasoning_parser(server_args: Any) -> str:
    """The engine's reasoning parser (``--reasoning-parser``) as its server
    arguments carry it, for the ``engine_reasoning_parser`` label; "" when it
    runs none, and for an ``auto`` the engine has not resolved to a name yet
    (the label names a parser, never the request to pick one)."""
    parser = _resolved_reasoning_parser(server_args)
    if parser is _UNKNOWN or parser == "auto":
        return ""
    return str(parser or "")


def sglang_constrained_decoding_start(server_args: Any) -> str:
    """Where SGLang starts a request's grammar on a thinking prompt. With
    ``--reasoning-parser`` the scheduler wraps its grammar backend in a reasoner
    that defers the grammar until the parser's thought-end sequence has been
    generated when the request asks for reasoning (``require_reasoning``, which
    the Router sets on a thinking prompt): ``after_reasoning``. Without a parser
    the grammar runs from the first generated token: ``first_token``. "" when
    the server arguments predate the reasoning parser, and for an ``auto`` the
    engine has not resolved (its detection may find no parser, and then the
    grammar runs from the first token), which leaves the Router to the shape
    that fits either kind of engine."""
    parser = _resolved_reasoning_parser(server_args)
    if parser is _UNKNOWN or parser == "auto":
        return ""
    if parser:
        return CONSTRAINED_DECODING_AFTER_REASONING
    return CONSTRAINED_DECODING_FIRST_TOKEN


def tokenspeed_constrained_decoding_start() -> str:
    """Where TokenSpeed starts a request's grammar on a thinking prompt: from
    the first generated token, whatever the reasoning parser. Its grammar
    manager takes no reasoning flag and its backends start every compiled
    grammar at once (the token-gated reasoner wrapper of earlier versions is
    gone); ``--reasoning-parser`` only has a JSON-schema constraint rewritten
    into a structural tag that lets the thought precede the JSON, which is
    still a grammar from the first token, and a structural tag from the Router
    is taken as it is. So: ``first_token``."""
    return CONSTRAINED_DECODING_FIRST_TOKEN


def sglang_grammar_backend(server_args: Any) -> str:
    """The grammar backend SGLang's scheduler runs, as its server arguments
    resolve it: ``none`` without the scheduler's tokenizer
    (``--skip-tokenizer-init``), since its grammar manager builds no backend
    then whatever the flag says; else ``--grammar-backend`` as the engine
    resolved it (``xgrammar`` when it was not given, the engine's default,
    which its resolution hook declares and older releases set in place); ""
    when the server arguments have no such field at all (say nothing: the
    servicer then takes the engine's default)."""
    if getattr(server_args, "skip_tokenizer_init", False):
        return GRAMMAR_BACKEND_NONE
    backend = _resolved_argument(server_args, "grammar_backend")
    if backend is _UNKNOWN:
        return ""
    return str(backend or SGLANG_DEFAULT_GRAMMAR_BACKEND)


def sglang_supports_thinking_budget(server_args: Any, tokenizer: Any) -> bool:
    """Whether SGLang installs a reasoner grammar with a live token filter.

    The scheduler initializes the filter from its parser's excluded tokens or
    the server-wide limit. A per-request value alone cannot activate it.
    """
    parser_name = engine_reasoning_parser(server_args)
    if (
        not parser_name
        or tokenizer is None
        or _resolved_argument(server_args, "enable_strict_thinking") is not True
        or sglang_grammar_backend(server_args) != "xgrammar"
    ):
        return False

    from sglang.srt.environ import envs
    from sglang.srt.parser.reasoning_parser import ReasoningParser

    detector = ReasoningParser(
        model_type=parser_name, stream_reasoning=False, tokenizer=tokenizer
    ).detector
    return bool(detector.get_think_end_token_ids(tokenizer)) and (
        bool(detector.think_excluded_tokens) or envs.SGLANG_MAX_THINK_TOKENS.get() >= 0
    )


def tokenspeed_grammar_backend(server_args: Any) -> str:
    """The grammar backend TokenSpeed's scheduler runs, as its server arguments
    resolve it: ``--grammar-backend`` when given (``xgrammar`` or ``none``);
    when it was not given the engine starts from ``none`` and flips the
    checkpoints it defaults otherwise to ``xgrammar`` once it has read the
    checkpoint, so an unset flag reads as the resolved default when the engine
    has read it, and as "" (unknown: say nothing, the servicer then judges
    nothing ahead of the engine) when it has not, or when its own post-init
    has not run yet (the raw argument is then None); "" too when the server
    arguments have no such field."""
    backend = getattr(server_args, "grammar_backend", _UNKNOWN)
    if backend is _UNKNOWN or backend is None:
        return ""
    backend = str(backend)
    if backend == GRAMMAR_BACKEND_NONE and getattr(server_args, "_grammar_backend_unset", False):
        beam_checkpoint = getattr(server_args, "_beam_checkpoint", None)
        if beam_checkpoint is None:
            return ""
        return "xgrammar" if beam_checkpoint else GRAMMAR_BACKEND_NONE
    return backend


def grammar_backend_entry(args_dict: dict[str, Any], backend: str) -> None:
    """Write the resolved ``backend`` under :data:`GRAMMAR_BACKEND_KEY` in the
    ``server_args`` the servicer reports, in place of the raw argument (None
    before the engine resolves it, or a default the engine flips later); an
    empty ``backend`` (nothing known) leaves no key, so the servicer judges
    nothing ahead of the engine."""
    args_dict.pop(GRAMMAR_BACKEND_KEY, None)
    if backend:
        args_dict[GRAMMAR_BACKEND_KEY] = backend


def grammar_start_labels(server_args: Any, start: str) -> dict[str, str]:
    """The two labels as ``server_args`` entries, for the servicers that carry
    their labels there: the parser when the engine runs one, the start when the
    rule says (an empty value is left out, as the Router would drop it)."""
    labels = {}
    parser = engine_reasoning_parser(server_args)
    if parser:
        labels[ENGINE_REASONING_PARSER_KEY] = parser
    if start:
        labels[CONSTRAINED_DECODING_START_KEY] = start
    return labels


def installed_xgrammar_version() -> str:
    """The version of the xgrammar distribution installed beside the engine
    (the launchers run in the engine's own environment), from its metadata,
    without importing it; "" when none is installed."""
    try:
        return importlib.metadata.version("xgrammar")
    except importlib.metadata.PackageNotFoundError:
        return ""


def _release_numbers(version: str) -> tuple[int, int, int] | None:
    """The leading ``major.minor.patch`` of a version string (``0.1.32``,
    ``0.2.7``; ``0.1.33rc1`` and ``0.1.33.dev2`` read as ``(0, 1, 33)``, a
    build of that release); None when it starts with nothing of the kind."""
    match = re.match(r"\s*(\d+)(?:\.(\d+))?(?:\.(\d+))?", version or "")
    if match is None:
        return None
    major, minor, patch = (int(part) if part else 0 for part in match.groups())
    return major, minor, patch


def structural_tag_vocabulary(grammar_backend: str, xgrammar_version: str | None = None) -> str:
    """The ``structural_tag_vocabulary`` label for an engine whose grammar
    backend resolves to ``grammar_backend``: ``older`` when that backend runs
    xgrammar (:data:`_XGRAMMAR_BACKENDS`) and the installed xgrammar
    (``xgrammar_version``; the distribution's metadata when not given)
    predates :data:`XGRAMMAR_CURRENT_VOCABULARY_SINCE`; ``xgrammar-0.2.7``
    from :data:`XGRAMMAR_STRICT_UNDER_AUTO_SINCE` on when the backend is
    resolved; "" for a release between the two, no xgrammar at all, a version
    that does not parse, and a backend with a vocabulary of its own or none
    (``llguidance``, ``outlines``, ``none``), so nothing is said and the Router
    keeps the current spelling."""
    backend = str(grammar_backend or "").strip().lower().split(":", 1)[0]
    if backend not in _XGRAMMAR_BACKENDS:
        return ""
    version = installed_xgrammar_version() if xgrammar_version is None else xgrammar_version
    numbers = _release_numbers(version)
    if numbers is None:
        return ""
    if numbers < XGRAMMAR_CURRENT_VOCABULARY_SINCE:
        return STRUCTURAL_TAG_VOCABULARY_OLDER
    if backend and numbers >= XGRAMMAR_STRICT_UNDER_AUTO_SINCE:
        return STRUCTURAL_TAG_VOCABULARY_XGRAMMAR_0_2_7
    return ""


def structural_tag_vocabulary_entry(args_dict: dict[str, Any], grammar_backend: str) -> None:
    """Write the ``structural_tag_vocabulary`` label into the ``server_args``
    the servicer reports (:func:`structural_tag_vocabulary` for the engine's
    resolved ``grammar_backend``); an empty verdict leaves no key, as the
    Router would drop it."""
    args_dict.pop(STRUCTURAL_TAG_VOCABULARY_KEY, None)
    vocabulary = structural_tag_vocabulary(grammar_backend)
    if vocabulary:
        args_dict[STRUCTURAL_TAG_VOCABULARY_KEY] = vocabulary


# The resolved grammar backends, by engine, that are known, enforce a JSON
# schema themselves and are not xgrammar, the one backend a structural tag is
# spelled for (:func:`answer_schema_in_place_of_tag`). vLLM names a backend
# with or without options (``guidance:...``); SGLang's ``outlines`` compiles
# no structural tag at all. TokenSpeed runs xgrammar or nothing, so its
# servicer has no such backend and hands every tag on; TensorRT-LLM's Python
# servicer lives with its engine.
VLLM_SCHEMA_BACKENDS = ("guidance", "outlines", "lm-format-enforcer")
SGLANG_SCHEMA_BACKENDS = ("llguidance", "outlines")


def answer_schema_in_place_of_tag(
    structural_tag: str,
    grammar_backend: str,
    schema_backends: tuple[str, ...],
    bounded: bool = False,
) -> str | None:
    """The JSON schema to send in place of a structural tag that is a JSON
    answer's schema alone, where the engine's resolved ``grammar_backend`` is
    one of its ``schema_backends``; None for every other tag and backend,
    which leaves the tag as it came. With ``bounded`` only a tag whose node
    bounds the white space counts, and a tag that never names the bound is
    left unparsed.

    A structural tag is spelled for xgrammar, and a caller that bounds the
    white space of a JSON answer wraps its schema in a tag of that one node.
    A backend the tag is not spelled for enforces the schema itself: it gets
    the schema, as it does where nothing bounds the white space, and the
    bound only the tag carries is dropped. Under xgrammar, the engine's
    default, no backend and a name the servicer does not know the tag goes
    on. The tag is the schema alone when its ``format`` is a ``json_schema``
    node in the plain JSON style that excludes nothing: a call's tag, and an
    answer's tag with anything around its schema, stay tags. The schema is
    written with its keys in the order the tag carries them, the order a
    grammar writes an object's properties in."""
    if str(grammar_backend).strip().split(":", 1)[0] not in schema_backends:
        return None
    if bounded and '"max_whitespace_cnt"' not in structural_tag:
        return None
    try:
        tag = json.loads(structural_tag)
    except ValueError:
        return None
    node = tag.get("format") if isinstance(tag, dict) else None
    if not isinstance(node, dict) or node.get("type") != "json_schema":
        return None
    excludes = node.get("excludes")
    if node.get("style", "json") != "json" or (isinstance(excludes, list) and excludes):
        return None
    if "json_schema" not in node or (bounded and "max_whitespace_cnt" not in node):
        return None
    return json.dumps(node["json_schema"], separators=(",", ":"), ensure_ascii=False)


@functools.cache
def warn_not_a_refusal(kind: type[BaseException], handed: str) -> None:
    """Said once per process for each kind of error and each ``handed``: the
    engine's validation raised an error that is none of its refusals, so the
    call itself broke, and ``handed`` says what the engine is handed all the
    same."""
    logger.warning(
        "the engine's validation raised %s, which is none of its refusals: the call itself "
        "broke, and %s; said once for this kind of error, the debug log holds each one",
        kind.__name__,
        handed,
    )


def answer_schema_the_engine_judges(
    structural_tag: str,
    grammar_backend: str,
    validate: Callable[[str], None] | None,
    refusals: tuple[type[BaseException], ...] = (Exception,),
) -> str | None:
    """The JSON schema to send in place of a structural tag that is a JSON
    answer's schema alone and bounds its white space
    (:func:`answer_schema_in_place_of_tag`) where vLLM runs xgrammar, pinned
    or as the first backend of ``auto``, and the engine's own validation
    refuses that schema under xgrammar; None under every other backend, for
    every other tag, and where the engine takes the schema, which leaves the
    tag.

    The engine validates a plain schema alone: one with a feature xgrammar
    lacks, or one xgrammar fails to convert, is refused under a pinned
    xgrammar and falls to the second backend under ``auto``. Inside a tag the
    first goes to xgrammar unjudged, with the feature dropped, and the second
    is refused under ``auto`` too, whose second backend reads no such tag.
    Such a schema goes as the schema, so the engine answers it as it did
    before a tag carried the bound; a tag without the bound is not one the
    bound brought and stays a tag. ``validate`` hands a plain schema to the
    engine's own validation, which raises where it refuses: no rule of the
    engine is kept here, and an error of any kind sends the schema.
    ``refusals`` names the errors that validation refuses by, which the
    engine's servicer knows: an error of another kind is a call that broke,
    as a request of the engine's own class that a later release no longer
    takes, and a warning says so once per process for each kind of error;
    without ``refusals`` every error reads as a refusal. The debug log holds
    every error. An engine that has none (None) gets the schema for every
    such tag."""
    schema = answer_schema_in_place_of_tag(
        structural_tag, grammar_backend, ("auto", "xgrammar"), bounded=True
    )
    if schema is None or validate is None:
        return schema
    try:
        validate(schema)
    except Exception as error:
        if not isinstance(error, refusals):
            warn_not_a_refusal(
                type(error),
                "the schema goes to the engine as the schema, without the bound on white "
                "space of the structural tag it came in",
            )
        logger.debug("the engine's validation raised on the plain schema: %r", error)
        return schema
    return None
