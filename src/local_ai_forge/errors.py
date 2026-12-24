"""One error type for every expected failure.

`code` is stable and translated by the interface, `hint` says what to do next.
Anything that is not a ForgeError is a bug and is reported as such.
"""

from __future__ import annotations

from typing import Any


class ForgeError(Exception):
    def __init__(self, code: str, message: str, hint: str = "", *, status: int = 400, details: Any = None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.hint = hint
        self.status = status
        self.details = details

    def as_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"code": self.code, "message": self.message}
        if self.hint:
            out["hint"] = self.hint
        if self.details is not None:
            out["details"] = self.details
        return out


def not_found(what: str, identifier: object) -> ForgeError:
    return ForgeError("not_found", f"No {what} with the identifier {identifier}.", status=404)
