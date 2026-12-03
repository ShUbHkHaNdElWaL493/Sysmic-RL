"""Sysmic RL: single-object pick-and-place for the two-armed Sysmic robot in MuJoCo.

The object comes from a PCD file; a task is `table_to_shelf` (pick it from the table in front of the robot, place it on
the robot's shelf riser) or `shelf_to_table`. The pipeline is modular planning first (object model -> grasp -> placement
-> motion planning -> execution); learning (BC / RL on top of the planner) comes last. See README.md for the roadmap.

The subpackages are added milestone by milestone; `import sysmic_rl` stays lightweight (nothing heavy is imported here).
"""
from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("sysmic-rl")
except PackageNotFoundError:          # a source tree that is not installed
    __version__ = "0+unknown"

__all__ = ["__version__", "main"]


def main(argv: list[str] | None = None) -> int:
    """Entry point of the `sysmic-rl` script. The task commands (`run`, `eval`) arrive with the task executor."""
    import sys

    args = list(sys.argv[1:] if argv is None else argv)
    if args[:1] == ["--version"]:
        print(__version__)
        return 0
    print(f"sysmic-rl {__version__}: no commands yet (the task CLI comes with the task executor, see README.md)")
    return 0
