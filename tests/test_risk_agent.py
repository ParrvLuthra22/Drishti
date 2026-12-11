import sys
from collections.abc import Iterator
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from drishti.crowd.analyser import CrowdMetrics
from drishti.intelligence.risk_agent import (
    NVIDIA_BASE_URL,
    PROVIDERS,
    RiskAgent,
    _parse_summary,
    clear_summary_cache,
    llm_config,
)

MODULE = "drishti.intelligence.risk_agent"
CHAT_CLASSES = {"groq": "ChatGroq", "nvidia": "ChatOpenAI", "anthropic": "ChatAnthropic"}
ANOMALY = {"smoothed_score": 0.02, "anomaly_level": "anomaly", "is_anomaly": True}


@pytest.fixture(autouse=True)
def clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ignore the developer's own keys, provider choice and tracing settings."""
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    for key_var, model_var, _ in PROVIDERS.values():
        monkeypatch.delenv(key_var, raising=False)
        if model_var:
            monkeypatch.delenv(model_var, raising=False)
    monkeypatch.setenv("LANGCHAIN_TRACING_V2", "false")
    monkeypatch.setenv("LANGSMITH_TRACING", "false")
    clear_summary_cache()


@pytest.fixture(autouse=True)
def chats() -> Iterator[dict[str, MagicMock]]:
    """Every chat client is mocked in every test, so none can reach a real API."""
    with patch.multiple(MODULE, **{name: MagicMock() for name in CHAT_CLASSES.values()}):
        module = sys.modules[MODULE]
        yield {provider: getattr(module, name) for provider, name in CHAT_CLASSES.items()}


def use(monkeypatch: pytest.MonkeyPatch, provider: str) -> None:
    monkeypatch.setenv("LLM_PROVIDER", provider)
    monkeypatch.setenv(PROVIDERS[provider][0], "test-key")


def make_metrics(
    tracks: int = 1,
    density: str = "low",
    density_score: float = 0.05,
    flow: str = "calm",
    bottleneck_zones: list[str] | None = None,
) -> CrowdMetrics:
    return CrowdMetrics(
        camera_id="cam01",
        timestamp=1000.0,
        frame_id=7,
        total_tracks=tracks,
        density_level=density,
        density_score=density_score,
        avg_speed=0.0,
        flow_direction=flow,
        flow_score=0.0,
        bottleneck_detected=bool(bottleneck_zones),
        bottleneck_zones=bottleneck_zones or [],
    )


def assess(metrics: CrowdMetrics, **kwargs):
    return RiskAgent().assess("cam01", 7, 1000.0, metrics, **kwargs)


def high_risk_metrics(bottleneck: bool = True) -> CrowdMetrics:
    # 15 people is density 0.75 -> "high" (18 pts); chaotic flow is 20 pts.
    return make_metrics(
        tracks=15,
        density="high",
        density_score=0.75,
        flow="chaotic",
        bottleneck_zones=["gate_a"] if bottleneck else None,
    )


def test_low_risk_scenario() -> None:
    state = assess(make_metrics())
    assert state["risk_score"] < 25
    assert state["risk_level"] == "low"
    assert state["alert_required"] is False
    assert state["incident_summary"] == ""
    assert state["recommended_action"] == "Continue monitoring."


def test_high_risk_scenario() -> None:
    # 18 density + 20 chaotic + 15 bottleneck + 25.5 fight + 10 anomaly = 88.5
    state = assess(high_risk_metrics(), fight_probability=0.85, anomaly_result=ANOMALY)
    assert state["risk_score"] >= 75
    assert state["risk_level"] in ("high", "critical")
    assert state["alert_required"] is True
    assert state["incident_summary"]  # rule-based fallback, since the API key is unset
    assert "Bottleneck at: gate_a" in state["signals"]


def test_risk_score_is_the_weighted_sum() -> None:
    # Same scenario without the bottleneck: 18 + 20 + 25.5 + 10 = 73.5, which is only "high".
    state = assess(high_risk_metrics(bottleneck=False), fight_probability=0.85, anomaly_result=ANOMALY)
    assert state["risk_score"] == 73.5
    assert state["risk_level"] == "high"


def test_fight_alone_triggers_alert() -> None:
    state = assess(make_metrics(), fight_probability=0.9)
    assert state["risk_score"] == 27.0  # fight alone is 27 points, below the score threshold of 50
    assert state["risk_level"] == "moderate"
    assert state["alert_required"] is True
    assert state["fight_detected"] is True
    assert any("Possible fight detected (90% confidence)" in s for s in state["signals"])


def test_weak_fight_probability_does_not_alert() -> None:
    state = assess(make_metrics(), fight_probability=0.4)
    assert state["alert_required"] is False
    assert state["fight_detected"] is False


def assess_alert(fight_probability: float = 0.85):
    return assess(high_risk_metrics(), fight_probability=fight_probability, anomaly_result=ANOMALY)


@pytest.mark.parametrize("provider", list(PROVIDERS))
def test_summary_generation_uses_the_selected_provider(
    provider: str, monkeypatch: pytest.MonkeyPatch, chats: dict[str, MagicMock]
) -> None:
    use(monkeypatch, provider)
    chat = chats[provider]
    chat.return_value.invoke.return_value = SimpleNamespace(
        content="1) Possible fight with chaotic movement near gate A.\n"
        "2) Recommended immediate action: Dispatch two officers to gate A."
    )
    state = assess_alert()

    chat.assert_called_once()
    kwargs = chat.call_args.kwargs
    assert kwargs["model"] == PROVIDERS[provider][2]
    assert (kwargs["temperature"], kwargs["timeout"], kwargs["max_retries"]) == (0, 15, 1)
    assert all(not other.called for name, other in chats.items() if name != provider)
    assert state["incident_summary"] == "Possible fight with chaotic movement near gate A."
    assert state["recommended_action"] == "Dispatch two officers to gate A."

    # The prompt sent to the model carries the camera, score and signals.
    human = chat.return_value.invoke.call_args.args[0][1].content
    assert "Camera: cam01" in human and "Bottleneck at: gate_a" in human


def test_groq_is_the_default(monkeypatch: pytest.MonkeyPatch, chats: dict[str, MagicMock]) -> None:
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    assess_alert()
    chats["groq"].assert_called_once()


@pytest.mark.parametrize("provider", ["groq", "nvidia"])
def test_model_can_be_overridden(provider: str, monkeypatch: pytest.MonkeyPatch, chats: dict[str, MagicMock]) -> None:
    use(monkeypatch, provider)
    monkeypatch.setenv(PROVIDERS[provider][1], "some/other-model")
    assess_alert()
    assert llm_config() == (provider, "some/other-model")
    assert chats[provider].call_args.kwargs["model"] == "some/other-model"
    assert "reasoning_effort" not in chats[provider].call_args.kwargs


def test_nvidia_uses_the_nvidia_endpoint(monkeypatch: pytest.MonkeyPatch, chats: dict[str, MagicMock]) -> None:
    use(monkeypatch, "nvidia")
    assess_alert()
    assert chats["nvidia"].call_args.kwargs["base_url"] == NVIDIA_BASE_URL
    assert chats["nvidia"].call_args.kwargs["api_key"] == "test-key"


def assert_rule_based(state) -> None:
    assert "cam01" in state["incident_summary"]
    assert "Signals:" in state["incident_summary"]
    assert state["recommended_action"].startswith("Monitor situation")
    assert state["alert_required"] is True


@pytest.mark.parametrize("provider", list(PROVIDERS))
def test_fallback_when_api_key_missing(
    provider: str, monkeypatch: pytest.MonkeyPatch, chats: dict[str, MagicMock]
) -> None:
    monkeypatch.setenv("LLM_PROVIDER", provider)
    # A key for a different provider must not be used.
    for other, (key_var, _, _) in PROVIDERS.items():
        if other != provider:
            monkeypatch.setenv(key_var, "test-key")
    assert_rule_based(assess_alert())  # must not raise
    assert all(not chat.called for chat in chats.values())


@pytest.mark.parametrize("provider", list(PROVIDERS))
def test_fallback_when_llm_call_fails(
    provider: str, monkeypatch: pytest.MonkeyPatch, chats: dict[str, MagicMock]
) -> None:
    use(monkeypatch, provider)
    chats[provider].return_value.invoke.side_effect = TimeoutError("API timed out")
    assert_rule_based(assess_alert())


def test_fallback_when_provider_is_unknown(monkeypatch: pytest.MonkeyPatch, chats: dict[str, MagicMock]) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "grok")
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    assert_rule_based(assess_alert())
    assert all(not chat.called for chat in chats.values())


def test_no_llm_call_when_no_alert(monkeypatch: pytest.MonkeyPatch, chats: dict[str, MagicMock]) -> None:
    use(monkeypatch, "groq")
    assess(make_metrics())
    chats["groq"].assert_not_called()


@pytest.mark.parametrize(
    ("reply", "summary", "action"),
    [
        ("Fight at gate A.\nEvacuate the area.", "Fight at gate A.", "Evacuate the area."),
        (
            "**Summary:** Fight at gate A. **Recommended action:** Send security.",
            "Fight at gate A.",
            "Send security.",
        ),
        ("1) Fight at gate A. 2) Recommended: Send security.", "Fight at gate A.", "Send security."),
        ("Fight at gate A.", "Fight at gate A.", ""),
    ],
)
def test_parse_summary_formats(reply: str, summary: str, action: str) -> None:
    assert _parse_summary(reply) == (summary, action)


def test_repeated_alert_reuses_the_cached_summary(
    monkeypatch: pytest.MonkeyPatch, chats: dict[str, MagicMock]
) -> None:
    use(monkeypatch, "groq")
    invoke = chats["groq"].return_value.invoke
    invoke.return_value = SimpleNamespace(content="Fight at gate A.\nSend security.")
    first = assess_alert(0.85)
    second = assess_alert(0.87)  # same situation
    assert invoke.call_count == 1
    assert second["incident_summary"] == first["incident_summary"] == "Fight at gate A."
