"""Log lines about a failed request, without the exception's text above DEBUG.

The text of an engine's or a library's exception can quote the request: its
stop strings, a piece of its schema, the URL of its media.
"""

from __future__ import annotations

import contextlib
import logging
import traceback
from collections.abc import Iterator


def log_failure(
    logger: logging.Logger,
    level: int,
    line: str,
    *args: object,
    exc: BaseException,
    stack: bool = False,
) -> None:
    """Log ``line % args`` with the class of ``exc``, the classes it was raised
    from, the HTTP status one of them carries and the length of its text, and
    from ERROR up or with `stack` their stacks. The text is logged at DEBUG."""
    chain = list(raised_from(exc))
    classes = " from ".join(type(raised).__name__ for raised in chain)
    for raised in chain:
        with contextlib.suppress(Exception):  # a `status` property can raise
            if isinstance(raised.status, int) and 100 <= raised.status <= 599:
                classes += f" (HTTP status {raised.status})"
                break
    stacks = ""
    if stack or level >= logging.ERROR:
        stacks = "".join(
            f"\nTraceback (most recent call last):\n"
            f"{''.join(traceback.format_tb(raised.__traceback__))}{type(raised).__name__}"
            for raised in reversed(chain)
        )
    length: object = "?"
    with contextlib.suppress(Exception):  # its `__str__` can raise
        length = len(str(exc))
    logger.log(
        level,
        f"{line}: %s, message of %s characters%s",
        *args,
        classes,
        length,
        stacks,
        stacklevel=2,
    )
    logger.debug(line, *args, exc_info=exc, stacklevel=2)


def raised_from(exc: BaseException | None) -> Iterator[BaseException]:
    """`exc` and the exceptions it was raised from, newest first."""
    seen: set[int] = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        yield exc
        # As the traceback reads it: the explicit cause (`from`), else the
        # exception being handled when this one was raised.
        exc = exc.__cause__ if exc.__suppress_context__ else exc.__context__
