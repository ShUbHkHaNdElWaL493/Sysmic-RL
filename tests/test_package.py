"""The package root: lightweight import, lazy attributes, the `sysmic-rl` command line (no env is built)."""
import subprocess
import sys

import pytest

import sysmic_rl


def test_import_is_lightweight():
    """`import sysmic_rl` must not pull in MuJoCo, torch or SB3 (the env works without the training dependencies)."""
    code = ("import sys, sysmic_rl; heavy = [m for m in ('mujoco', 'torch', 'stable_baselines3') if m in sys.modules]; "
            "print(','.join(heavy))")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.strip()
    assert out == "", f"imported eagerly: {out}"


def test_lazy_attributes_and_version():
    from sysmic_rl.env import SysmicBotConfig, SysmicBotEnv
    assert sysmic_rl.SysmicBotEnv is SysmicBotEnv and sysmic_rl.SysmicBotConfig is SysmicBotConfig
    assert sysmic_rl.env is sys.modules["sysmic_rl.env"]
    assert isinstance(sysmic_rl.__version__, str) and sysmic_rl.__version__
    assert {"env", "imitation", "training", "SysmicBotEnv", "main"} <= set(dir(sysmic_rl))
    with pytest.raises(AttributeError):
        sysmic_rl.no_such_thing


def test_cli_usage_and_unknown_command(capsys):
    assert sysmic_rl.main([]) == 0
    out = capsys.readouterr().out
    assert all(cmd in out for cmd in sysmic_rl.COMMANDS)
    assert sysmic_rl.main(["--help"]) == 0
    assert sysmic_rl.main(["--version"]) == 0 and sysmic_rl.__version__ in capsys.readouterr().out
    assert sysmic_rl.main(["nope"]) == 2
    assert "unknown command" in capsys.readouterr().err


def test_cli_dispatches_to_the_module():
    """`sysmic-rl evaluate --help` runs the module's own argparse under the sub-command's name (in a fresh process, as
    the real script does: a module already imported in this process would make runpy warn)."""
    code = "import sys, sysmic_rl; sys.exit(sysmic_rl.main(['evaluate', '--help']))"
    r = subprocess.run([sys.executable, "-W", "error::RuntimeWarning", "-c", code], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert r.stdout.startswith("usage: sysmic-rl evaluate") and "--episodes" in r.stdout
