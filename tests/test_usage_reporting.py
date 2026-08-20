from datetime import datetime, timezone
from typing import Any

from agent.account_usage import AccountUsageSnapshot, AccountUsageWindow
from agent.usage_reporting import (
    QuotaSnapshotStore,
    build_usage_report,
    observed_weekly_delta,
    opaque_fingerprint,
    render_usage_report,
    session_counters_from_agent,
    weekly_window,
)


def quota(used: Any, *, fetched: Any = 1000, reset: Any = "reset", fingerprint: Any = "opaque", provider: str = "openai-codex", duration: Any = 604800):
    return {"used_percent": used, "fetched_at": fetched, "reset_at": reset, "fingerprint": fingerprint, "provider": provider, "duration_seconds": duration}


def test_report_keeps_session_tokens_separate_from_provider_quota():
    snapshot = AccountUsageSnapshot(
        provider="openai-codex",
        source="fixture",
        fetched_at=datetime.now(timezone.utc),
        windows=(
            AccountUsageWindow("5h account window", 25),
            AccountUsageWindow("Weekly account window", 40),
        ),
    )
    report = build_usage_report(snapshot=snapshot, session={"total_tokens": 1234})
    assert report["session"]["total_tokens"] == 1234
    assert report["windows"][1]["used_percent"] == 40
    assert "Session tokens: 1,234" in render_usage_report(report)
    assert "5h account window: 25% used / 75% remaining" in render_usage_report(report)


def test_weekly_selection_uses_explicit_duration_for_primary_window():
    snapshot = AccountUsageSnapshot(
        provider="openai-codex",
        source="fixture",
        fetched_at=datetime.now(timezone.utc),
        windows=(AccountUsageWindow("Primary account window (duration unknown)", 66, duration_seconds=604800),),
    )
    report = build_usage_report(snapshot=snapshot)
    assert report["windows"][0]["label"] == "Primary account window (duration unknown)"
    assert report["windows"][0]["duration_seconds"] == 604800
    assert weekly_window(snapshot) == {
        "used_percent": 66.0,
        "reset_at": None,
        "fingerprint": None,
    }


def test_active_agent_counters_are_projected_without_network_data():
    class Agent:
        session_input_tokens = 12
        session_output_tokens = 8
        session_total_tokens = 20
        session_api_calls = 2

    counters = session_counters_from_agent(Agent())
    assert counters["total_tokens"] == 20
    assert counters["api_calls"] == 2


def test_delta_suppresses_unsafe_comparisons():
    assert observed_weekly_delta(quota(10, fetched=1050), quota(20, fetched=1060), now=1100) == {"percentage_points": 10.0, "label": "Observed weekly account-window change while this session ran", "attributable": False, "note": "Approximate/non-attributable: parallel Hermes sessions or external Codex usage may contribute."}
    assert observed_weekly_delta(quota(10), quota(20, fingerprint="changed"), now=1100) is None
    assert observed_weekly_delta(quota(20), quota(10), now=1100) is None
    assert observed_weekly_delta(quota(10), quota(20, reset="new"), now=1100) is None
    assert observed_weekly_delta(quota(10, fetched=0), quota(20), now=2000) is None
    assert observed_weekly_delta(quota("bad"), quota(20), now=1100) is None
    assert observed_weekly_delta(quota(10, reset=[]), quota(20, reset=[]), now=1100) is None
    assert observed_weekly_delta(quota(10, fingerprint=None), quota(20, fingerprint=None), now=1100) is None
    assert observed_weekly_delta(quota(10, fetched=1050), quota(20, fetched=1060, provider="anthropic"), now=1100) is None
    assert observed_weekly_delta(quota(10, fetched=1050), quota(20, fetched=1060, duration=18000), now=1100) is None
    assert observed_weekly_delta(quota(10, fetched=1060), quota(20, fetched=1050), now=1100) is None
    assert observed_weekly_delta(quota(10, reset=None), quota(20, reset=None), now=1100) is None


def test_delta_requires_explicit_weekly_duration():
    assert observed_weekly_delta(quota(10, duration=None), quota(20, duration=None), now=1100) is None


def test_snapshot_store_does_not_turn_malformed_state_into_a_delta(tmp_path):
    path = tmp_path / "usage-quota-snapshots.json"
    path.write_text('{"sessions": ["not a mapping"]}', encoding="utf-8")
    store = QuotaSnapshotStore(path)
    assert store.get("session") == {}
    store.record("session", "end", quota(20))
    assert store.get("session")["end"]["used_percent"] == 20


def test_first_read_has_no_lifecycle_start_snapshot(tmp_path):
    store = QuotaSnapshotStore(tmp_path / "usage.json")
    # `hermes usage` reads this store but only lifecycle hooks may write start.
    assert store.get("delayed-session") == {}


def test_opaque_fingerprint_does_not_expose_input():
    token = "Bearer secret-token-do-not-print"
    fingerprint = opaque_fingerprint(token)
    assert fingerprint is not None
    assert token not in fingerprint
    assert len(fingerprint) == 16


def test_mixed_provider_routes_are_explicit():
    report = build_usage_report(
        snapshot=None,
        session={"total_tokens": 30},
        route_breakdown=(
            {"provider": "openrouter", "total_tokens": 10},
            {"provider": "anthropic", "total_tokens": 20},
        ),
    )
    assert len(report["route_breakdown"]) == 2
    assert "Route/provider breakdown:" in render_usage_report(report)
