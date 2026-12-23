import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "travel_planner"), str(ROOT)]
os.environ["LANGSMITH_TRACING"] = "false"

import pytest

from logger import TrajectoryLogger


@pytest.fixture(autouse=True)
def no_trajectory_log(monkeypatch):
    monkeypatch.setattr(TrajectoryLogger, "log_step", lambda self, **kwargs: None)
