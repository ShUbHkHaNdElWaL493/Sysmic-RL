"""Shared pytest setup: the package on the path and one env for test_env.py and test_imitation.py (built once)."""
import sys
import warnings
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

from sysmic_rl.env import SysmicBotConfig, SysmicBotEnv  # noqa: E402

warnings.filterwarnings("ignore", message="No reachable table pose")


@pytest.fixture(scope="session")
def cfg():
    c = SysmicBotConfig()          # the real mjcf/sysmic_v2_scene.xml
    c.scene.reach_samples = 30000  # faster start-up; sparser clouds make some resets fall back (see the workspace test)
    return c


@pytest.fixture(scope="session")
def env(cfg):
    return SysmicBotEnv(cfg)
