"""Sysmic RL: pick-and-place for the simulated two-armed Sysmic robot (MuJoCo + Gymnasium + SB3).

Subpackages (dependencies point one way: env <- imitation <- training):
  sysmic_rl.env        the world: scene, utensils, Gymnasium env, reward (MuJoCo, no torch)
  sysmic_rl.imitation  the teacher: scripted expert, demonstrations, behaviour cloning
  sysmic_rl.training   the learner: SAC fine-tuning, evaluation (torch + stable-baselines3)

`import sysmic_rl` imports none of them; they load on first use (sysmic_rl.env, sysmic_rl.SysmicBotEnv, ...).

Command line (the `sysmic-rl` script in pyproject.toml):
  sysmic-rl collect ...       python -m sysmic_rl.imitation.collect ...
  sysmic-rl relabel FILES     python -m sysmic_rl.imitation.dataset --relabel FILES
  sysmic-rl pretrain-bc ...   python -m sysmic_rl.training.pretrain_bc ...
  sysmic-rl train-sac ...     python -m sysmic_rl.training.train_sac ...
  sysmic-rl evaluate ...      python -m sysmic_rl.training.evaluate ...
"""
from __future__ import annotations

import importlib
from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("sysmic-rl")
except PackageNotFoundError:          # a source tree that is not installed
    __version__ = "0+unknown"

COMMANDS = {                          # sub-command -> (module run as __main__, one-line help)
    "collect": ("sysmic_rl.imitation.collect", "record expert (or DAgger) demonstrations"),
    "relabel": ("sysmic_rl.imitation.dataset", "rewrite demo rewards for the current RewardConfig"),
    "pretrain-bc": ("sysmic_rl.training.pretrain_bc", "behaviour cloning -> bc_sac.zip"),
    "train-sac": ("sysmic_rl.training.train_sac", "demo-seeded SAC fine-tuning"),
    "evaluate": ("sysmic_rl.training.evaluate", "success rate of the expert or a model"),
}
_SUBPACKAGES = ("env", "imitation", "training")
_LAZY = {"SysmicBotEnv": "sysmic_rl.env", "SysmicBotConfig": "sysmic_rl.env"}

__all__ = ["__version__", "main", "COMMANDS", *_SUBPACKAGES, *_LAZY]


def __getattr__(name):                # PEP 562: load on first access, so `import sysmic_rl` stays light
    if name in _SUBPACKAGES:
        return importlib.import_module(f"{__name__}.{name}")
    if name in _LAZY:
        return getattr(importlib.import_module(_LAZY[name]), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(__all__))


def _usage() -> str:
    width = max(map(len, COMMANDS))
    rows = "\n".join(f"  {c:<{width}}  {h}" for c, (_, h) in COMMANDS.items())
    return (f"usage: sysmic-rl <command> [args ...]   (sysmic-rl <command> --help for its options)\n\n"
            f"commands:\n{rows}\n\nsysmic-rl {__version__}")


def main(argv: list[str] | None = None) -> int:
    """Entry point of the `sysmic-rl` script: run a sub-command's module CLI with the remaining arguments."""
    import runpy
    import sys

    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] in ("-h", "--help"):
        print(_usage())
        return 0
    if args[0] == "--version":
        print(__version__)
        return 0
    if args[0] not in COMMANDS:
        print(f"sysmic-rl: unknown command {args[0]!r}\n\n{_usage()}", file=sys.stderr)
        return 2
    cmd, rest = args[0], args[1:]
    if cmd == "relabel" and rest and rest[0] not in ("-h", "--help"):
        rest = ["--relabel", *rest]
    sys.argv = [f"sysmic-rl {cmd}", *rest]
    runpy.run_module(COMMANDS[cmd][0], run_name="__main__")   # keeps sys.argv[0], so --help says "sysmic-rl <cmd>"
    return 0
