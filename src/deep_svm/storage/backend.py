"""Backend factory. Named targets, never raw paths (REPO_BUILD_GUIDE §6).

The point of this seam is that migrating from a local store to a warehouse is a
CONFIG change, not a code change (§1.5). Nothing outside this module knows where
the data physically lives, so nothing outside this module has to change.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


class BackendError(RuntimeError):
    pass


@dataclass(frozen=True)
class Backend:
    """Where writes go. `name` is the target name from settings.yaml."""

    name: str
    root: Path

    def path_for(self, table: str) -> Path:
        return self.root / f"{table}.parquet"


def get_backend(name: str, targets: dict[str, dict[str, str]]) -> Backend:
    """Resolve a *named* target from config into a Backend.

    A raw connection string or path on the command line is how production gets
    clobbered, so this function is the only way to obtain a Backend.
    """
    if name not in targets:
        raise BackendError(
            f"unknown target {name!r}. Configured targets: {sorted(targets)}. "
            f"Add one to config/settings.yaml rather than passing a path."
        )
    spec = targets[name]
    kind = spec.get("kind", "local")
    if kind != "local":
        # Phase 4 (§2.4). Deliberately unimplemented rather than half-implemented:
        # a stub that silently wrote to the local store would be worse than this.
        raise BackendError(f"target {name!r} has kind={kind!r}, which is not implemented yet")
    root = Path(spec["root"])
    root.mkdir(parents=True, exist_ok=True)
    return Backend(name=name, root=root)
