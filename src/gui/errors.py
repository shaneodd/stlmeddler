"""One error dialect at the GUI boundary (Candidate 8).

Every Qt slot ends here: exceptions become typed dialogs and never
propagate into Qt. The classifier is pure — ``exception -> severity +
reason``, no Qt, unit-testable headless. Show glue renders exactly one
dialog; ``@report_errors`` wraps a whole slot so its failures classify,
display, and swallow. Named guards (``require_active_object`` /
``require_objects``) replace the drifted precondition warnings with one
message each.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable
from dataclasses import dataclass
from functools import wraps
from logging import getLogger
from typing import TYPE_CHECKING, Any, Literal, ParamSpec

from PyQt5.QtWidgets import QMessageBox, QWidget

if TYPE_CHECKING:
    from .scene import SceneModel

P = ParamSpec("P")

Severity = Literal["warning", "critical"]

logger = getLogger(__name__)

#: Uniform title for everything that was not a typed refusal.
UNEXPECTED_TITLE = "Unexpected error"


@dataclass(frozen=True)
class ErrorReport:
    """What the dialect says about one exception."""

    severity: Severity
    reason: str


def classify(exc: Exception) -> ErrorReport:
    """Map an exception to its severity and user-facing reason.

    ``ValueError`` (domain refusals — the Volume gate and friends) and
    ``OSError`` (file I/O) are recoverable problems: a warning reading as
    advice. Everything else is unexpected: critical, still showing the
    message so users have something to report; a messageless exception
    reports its type name instead of an empty body.
    """
    reason = str(exc) or type(exc).__name__
    if isinstance(exc, (ValueError, OSError)):
        return ErrorReport("warning", reason)
    return ErrorReport("critical", reason)


def _as_widget(parent: object) -> QWidget | None:
    """The dialog parent: *parent* when it is a widget, else parentless."""
    return parent if isinstance(parent, QWidget) else None


def report_exception(
    parent: object, context: str, exc: Exception, note: str = ""
) -> None:
    """Show exactly one dialect dialog for *exc*, titled by *context*.

    Warnings read as advice (the reason is the whole body); criticals carry
    the context so a report includes what was being attempted. Never raises.
    """
    report = classify(exc)
    reason = f"{report.reason}\n{note}" if note else report.reason
    widget = _as_widget(parent)
    if report.severity == "warning":
        QMessageBox.warning(widget, context, reason)
    else:
        # Zero-config traceback: ERROR records reach stderr through logging's
        # lastResort handler even when the app configures nothing.
        logger.error(context, exc_info=exc)
        QMessageBox.critical(widget, UNEXPECTED_TITLE, f"{context}: {reason}")


def report_errors(
    context: str,
) -> Callable[[Callable[P, None]], Callable[P, None]]:
    """Decorate a Qt slot so its failures become dialogs, never tracebacks.

    The decorated method's first argument is always the parent widget (its
    ``self``); on exception the dialect classifies, shows one dialog against
    that widget, and swallows — slots must not propagate into Qt. Decorated
    slots are void: their result on the failure path would be meaningless.

    The wrapper also mirrors Qt's own slot adaptation: a slot may declare
    fewer positional parameters than its signal emits. PyQt performs that
    trimming for plain methods by reading ``co_argcount``, but it sees a
    ``*args`` wrapper as variadic and passes *all* signal arguments (it
    ignores ``functools.wraps`` and ``__signature__``), so the boundary
    drops the extras itself. Without this, ``triggered.emit(checked)``
    would hand a stray bool to every zero-argument slot.
    """

    def decorate(slot: Callable[P, None]) -> Callable[P, None]:
        params = inspect.signature(slot).parameters
        has_varargs = any(p.kind is p.VAR_POSITIONAL for p in params.values())
        max_positional = sum(
            p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD) for p in params.values()
        )

        @wraps(slot)
        def boundary(*args: P.args, **kwargs: P.kwargs) -> None:
            call_args: tuple[Any, ...] = args
            if not has_varargs and len(call_args) > max_positional:
                call_args = call_args[:max_positional]
            try:
                slot(*call_args, **kwargs)
            except Exception as exc:  # noqa: BLE001 — the whole point is to catch all
                report_exception(args[0] if args else None, context, exc)

        return boundary

    return decorate


# --------------------------------------------------------------------- #
# Named precondition guards — one message per check, shared by all slots
# --------------------------------------------------------------------- #
def require_active_object(scene: SceneModel, parent: object) -> int | None:
    """The active object's index, or None with one warning if nothing is selected."""
    index = scene.active_index
    if index < 0:
        QMessageBox.warning(_as_widget(parent), "Warning", "Select an object first.")
        return None
    return index


def require_objects(scene: SceneModel, parent: object) -> bool:
    """True when the scene holds at least one object; one warning if not."""
    if not scene.get_objects():
        QMessageBox.warning(_as_widget(parent), "Warning", "Load an object first.")
        return False
    return True
