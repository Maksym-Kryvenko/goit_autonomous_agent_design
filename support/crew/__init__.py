"""
CrewAI version of the support system. It runs in its own uv environment (support/crew/.venv).

CrewAI reads these variables on import. They stop it from sending usage data and traces to crewai.com.
"""
import os

os.environ["CREWAI_DISABLE_TELEMETRY"] = "true"
os.environ["CREWAI_TRACING_ENABLED"] = "false"
