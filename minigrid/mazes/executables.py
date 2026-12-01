"""Find the client programs the way the shell would.

npm installs ``claude`` and ``codex`` as ``.cmd`` launchers on Windows, which
``subprocess`` cannot start by bare name. Resolving the full path first works on
every platform.
"""

from __future__ import annotations

import shutil


def resolve_command(command: list[str], env: dict[str, str] | None) -> list[str]:
    """``command`` with its program replaced by the full path, when it is found."""
    found = shutil.which(command[0], path=(env or {}).get("PATH"))
    return [found, *command[1:]] if found else list(command)
