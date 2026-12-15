import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pytest

from logger import TrajectoryLogger


@pytest.fixture(autouse=True)
def no_trajectory_log(monkeypatch):
    monkeypatch.setattr(TrajectoryLogger, "log_step", lambda self, **kwargs: None)
