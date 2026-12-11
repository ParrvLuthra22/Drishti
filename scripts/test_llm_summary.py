"""Check that the configured LLM provider really answers.

Runs the RiskAgent once on a high-risk state and prints the result. This calls the real API.
Exits with status 1 if the summary came from the rule-based fallback instead.

    uv run python scripts/test_llm_summary.py
    LLM_PROVIDER=nvidia uv run python scripts/test_llm_summary.py
"""

import logging
import sys
import time

from drishti.crowd.analyser import CrowdMetrics
from drishti.intelligence import risk_agent


class _Warnings(logging.Handler):
    def __init__(self) -> None:
        super().__init__(logging.WARNING)
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.messages.append(record.getMessage())


def main() -> int:
    try:
        provider, model = risk_agent.llm_config()
    except ValueError as exc:
        print(exc)
        return 1
    print(f"Provider:           {provider}")
    print(f"Model:              {model}")

    warnings = _Warnings()
    risk_agent.logger.addHandler(warnings)

    metrics = CrowdMetrics(
        camera_id="cam01",
        timestamp=time.time(),
        frame_id=1,
        total_tracks=12,
        density_level="high",
        density_score=0.6,
        avg_speed=0.0,
        flow_direction="chaotic",
        flow_score=0.9,
        bottleneck_detected=False,
        bottleneck_zones=[],
    )
    started = time.monotonic()
    state = risk_agent.RiskAgent().assess(
        "cam01", 1, metrics.timestamp, metrics, fight_probability=0.9
    )
    elapsed = time.monotonic() - started

    print(f"Risk:               {state['risk_score']}/100 ({state['risk_level']})")
    print(f"Incident summary:   {state['incident_summary']}")
    print(f"Recommended action: {state['recommended_action']}")
    print(f"Time:               {elapsed:.1f}s")

    if warnings.messages:
        print(f"\nFAILED: rule-based fallback, not the LLM.\n{warnings.messages[-1]}")
        return 1
    print("\nOK: the summary came from the LLM.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
