"""Hermetic coverage for runtime Kanban usage lifecycle handoffs."""

import json
import sqlite3
import time
from datetime import datetime, timezone

from agent.account_usage import AccountUsageSnapshot, AccountUsageWindow
from agent.usage_reporting import (
    LifecycleQuotaStore,
    build_lifecycle_usage_handoff,
    capture_quota_snapshot,
    lifecycle_end_quota,
    observed_weekly_delta,
    resolve_lifecycle_route,
    session_model_routes,
)
from gateway.kanban_watchers import render_kanban_usage_metrics
from tools.kanban_tools import _attach_usage_metrics


class QueuedSessionDB:
    def __init__(self):
        self._conn = sqlite3.connect(":memory:")
        self._conn.row_factory = sqlite3.Row
        self._conn.execute(
            """CREATE TABLE session_model_usage (
                session_id TEXT, model TEXT, billing_provider TEXT,
                billing_base_url TEXT, api_call_count INTEGER,
                input_tokens INTEGER, output_tokens INTEGER,
                cache_read_tokens INTEGER, cache_write_tokens INTEGER,
                reasoning_tokens INTEGER, task TEXT
            )"""
        )
        self.flushed = False

    def flush_token_counts(self):
        self.flushed = True

    def close(self):
        self._conn.close()


def test_handoff_flushes_queued_tokens_and_omits_endpoint_credentials():
    db = QueuedSessionDB()
    db._conn.execute(
        "INSERT INTO session_model_usage VALUES (?,?,?,?,?,?,?,?,?,?,?)",
        ("worker", "gpt-5", "openrouter", "https://user:secret@example.invalid/v1", 2, 11, 7, 0, 0, 0, "t_runtime"),
    )
    db._conn.commit()
    report = build_lifecycle_usage_handoff(
        session_db=db,
        worker_session_id="worker",
        task="t_runtime",
        run_started_at=100,
        ended_at=145,
        end_quota={"reason": "quota unavailable"},
    )
    encoded = json.dumps(report, sort_keys=True)
    assert db.flushed is True
    assert report["session"]["total"] == 18
    assert report["session"]["elapsed_seconds"] == 45
    assert "base_url" not in encoded
    assert "secret" not in encoded
    db.close()


def test_handoff_reads_legacy_empty_task_dimension_and_provider_without_quota():
    db = QueuedSessionDB()
    db._conn.execute(
        "INSERT INTO session_model_usage VALUES (?,?,?,?,?,?,?,?,?,?,?)",
        ("worker", "gpt-5.6", "openai-codex", "", 3, 21, 8, 5, 0, 2, ""),
    )
    db._conn.commit()
    routes = session_model_routes(db, "worker", task="t_runtime")
    assert routes == [{
        "model": "gpt-5.6",
        "provider": "openai-codex",
        "api_calls": 3,
        "input": 21,
        "output": 8,
        "cache_read": 5,
        "cache_write": 0,
        "reasoning": 2,
        "total": 36,
    }]
    report = build_lifecycle_usage_handoff(
        session_db=db,
        worker_session_id="worker",
        task="t_runtime",
        end_quota={"reason": "quota unavailable"},
    )
    assert report["provider"] == "openai-codex"
    assert report["session"]["total"] == 36
    assert report["session"]["api_calls"] == 3
    db.close()


def test_lifecycle_quota_store_is_profile_local_and_additive(tmp_path):
    store = LifecycleQuotaStore(tmp_path)
    store.record(
        task_id="t1", session_id="s1", run_id=9, phase="start",
        quota={"used_percent": 10, "reset_at": "r", "fingerprint": "opaque", "fetched_at": 100},
        provider="openrouter", base_url="https://secret.invalid",
    )
    store.record(
        task_id="t1", session_id="s1", run_id=9, phase="end",
        quota={"reason": "provider quota unavailable", "fetched_at": 101},
        provider="openrouter",
    )
    assert store.get(task_id="t1", session_id="s1", run_id=9, phase="start")["used_percent"] == 10
    assert store.get(task_id="t1", session_id="s1", run_id=9, phase="end")["reason"] == "provider quota unavailable"
    raw = (tmp_path / "state.db").read_bytes()
    assert b"secret.invalid" not in raw


def test_lifecycle_store_round_trip_produces_observed_delta(tmp_path):
    store = LifecycleQuotaStore(tmp_path)
    fetched = time.time() - 2
    common = {
        "reset_at": "2026-08-27T00:00:00Z",
        "fingerprint": "opaque-identity",
        "duration_seconds": 604800,
    }
    store.record(task_id="t1", session_id="s1", run_id=9, phase="start",
                 quota={**common, "used_percent": 20, "fetched_at": fetched}, provider="openai-codex")
    store.record(task_id="t1", session_id="s1", run_id=9, phase="end",
                 quota={**common, "used_percent": 30, "fetched_at": fetched + 1}, provider="openai-codex")
    start = store.get(task_id="t1", session_id="s1", run_id=9, phase="start")
    end = store.get(task_id="t1", session_id="s1", run_id=9, phase="end")
    assert start["duration_seconds"] == end["duration_seconds"] == 604800

    db = QueuedSessionDB()
    report = build_lifecycle_usage_handoff(
        session_db=db, worker_session_id="s1", task="t1",
        start_quota=start, end_quota=end,
    )
    assert report["observed_weekly_delta"] == {
        "percentage_points": 10.0,
        "label": "Observed weekly account-window change while this session ran",
        "attributable": False,
        "note": "Approximate/non-attributable: parallel Hermes sessions or external Codex usage may contribute.",
    }
    db.close()


def test_lifecycle_store_migrates_legacy_schema_without_credentials(tmp_path):
    conn = sqlite3.connect(tmp_path / "state.db")
    conn.execute("""CREATE TABLE kanban_usage_quota (
        task_id TEXT NOT NULL, session_id TEXT NOT NULL, run_id TEXT NOT NULL,
        phase TEXT NOT NULL, used_percent REAL, reset_at TEXT, fetched_at REAL,
        provider TEXT, base_url TEXT, fingerprint TEXT,
        PRIMARY KEY(task_id, session_id, run_id, phase)
    )""")
    conn.commit()
    conn.close()

    store = LifecycleQuotaStore(tmp_path)
    store.record(task_id="t1", session_id="s1", run_id=1, phase="end",
                 quota={"used_percent": 1, "duration_seconds": 604800}, provider="openrouter")
    conn = sqlite3.connect(tmp_path / "state.db")
    columns = {row[1] for row in conn.execute("PRAGMA table_info(kanban_usage_quota)")}
    conn.close()
    assert "duration_seconds" in columns
    assert store.get(task_id="t1", session_id="s1", run_id=1, phase="end")["duration_seconds"] == 604800


def test_delta_requires_same_identity_reset_and_fresh_snapshots():
    base = {"used_percent": 20, "reset_at": "same", "fingerprint": "opaque", "provider": "openai-codex", "duration_seconds": 604800}
    delta = observed_weekly_delta(
        {**base, "fetched_at": 100},
        {**base, "used_percent": 30, "fetched_at": 101},
        now=102,
    )
    assert delta is not None
    assert delta["percentage_points"] == 10
    assert observed_weekly_delta(
        {**base, "fetched_at": 100},
        {**base, "used_percent": 30, "fingerprint": "other", "fetched_at": 101},
        now=102,
    ) is None
    assert observed_weekly_delta(
        {**base, "fetched_at": 1},
        {**base, "used_percent": 30, "fetched_at": 101},
        now=10000,
    ) is None


def test_notification_renderer_is_bounded_and_privacy_safe():
    payload = {
        "usage_metrics": {
            "availability": "unavailable",
            "unavailable_reason": "quota unavailable",
            "session": {"total": 123, "input": 100, "output": 23, "api_calls": 2},
            "route_breakdown": [{"provider": "openrouter", "model": "gpt-5", "total": 123}],
        },
        "base_url": "https://token:secret@example.invalid",
    }
    rendered = render_kanban_usage_metrics(payload, max_chars=80)
    assert len(rendered) <= 80
    assert "secret" not in rendered
    assert "Usage metrics (runtime)" in rendered


def test_terminal_route_resolution_uses_legacy_provider_for_supported_quota(monkeypatch, tmp_path):
    db = QueuedSessionDB()
    db._conn.execute(
        "INSERT INTO session_model_usage VALUES (?,?,?,?,?,?,?,?,?,?,?)",
        ("worker", "gpt-5.6-luna", "openai-codex", "", 11, 31805, 2071, 203776, 0, 339, ""),
    )
    db._conn.commit()
    route = resolve_lifecycle_route(db, "worker", task="t_runtime", provider=None)
    assert route == {"provider": "openai-codex", "model": "gpt-5.6-luna"}

    snapshot = AccountUsageSnapshot(
        provider="openai-codex", source="test", fetched_at=datetime.now(timezone.utc),
        windows=(AccountUsageWindow(label="Weekly account window", used_percent=12.5, duration_seconds=604800),),
    )
    monkeypatch.setattr("agent.account_usage.fetch_account_usage", lambda *args, **kwargs: snapshot)
    _start, end = lifecycle_end_quota(
        task_id="t_runtime", session_id="worker", run_id=1,
        provider=route["provider"], profile_home=tmp_path,
    )
    assert end is not None
    report = build_lifecycle_usage_handoff(
        session_db=db, worker_session_id="worker", task="t_runtime", end_quota=end,
    )
    assert report["provider"] == "openai-codex"
    assert report["windows"][0]["remaining_percent"] == 87.5
    assert report["session"]["total"] == 237991
    db.close()


def test_supported_route_reports_auth_or_fetch_failure_not_unknown(monkeypatch):
    monkeypatch.setattr("agent.account_usage.fetch_account_usage", lambda *args, **kwargs: None)
    snapshot, reason = capture_quota_snapshot("openai-codex")
    assert snapshot is None
    assert reason == "provider quota fetch failed or credentials unavailable"


def test_terminal_attachment_resolves_legacy_provider_before_quota_fetch(monkeypatch, tmp_path):
    db = QueuedSessionDB()
    db._conn.execute(
        "INSERT INTO session_model_usage VALUES (?,?,?,?,?,?,?,?,?,?,?)",
        ("worker", "gpt-5.6-luna", "openai-codex", "", 11, 31805, 2071, 203776, 0, 339, ""),
    )
    db._conn.commit()
    snapshot = AccountUsageSnapshot(
        provider="openai-codex", source="test", fetched_at=datetime.now(timezone.utc),
        windows=(AccountUsageWindow(label="Weekly account window", used_percent=12.5, duration_seconds=604800),),
    )
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("HERMES_KANBAN_TASK", "t_runtime")
    monkeypatch.setenv("HERMES_SESSION_ID", "worker")
    monkeypatch.setenv("HERMES_KANBAN_RUN_ID", "1")
    monkeypatch.delenv("HERMES_PROVIDER", raising=False)
    monkeypatch.setattr("agent.account_usage.fetch_account_usage", lambda *args, **kwargs: snapshot)

    class RuntimeAgent:
        provider = None
        model = "gpt-5.6-luna"

    handoff = _attach_usage_metrics("t_runtime", None, session_db=db, runtime_agent=RuntimeAgent())
    report = handoff["usage_metrics"]
    assert report["provider"] == "openai-codex"
    assert report["windows"][0]["label"] == "Weekly account window"
    assert report["unavailable_reason"] is None
    stored = LifecycleQuotaStore(tmp_path).get(
        task_id="t_runtime", session_id="worker", run_id=1, phase="end"
    )
    assert stored["provider"] == "openai-codex"
    assert stored["reason"] is None
    db.close()


def test_terminal_attachment_preserves_counters_on_supported_fetch_failure(monkeypatch, tmp_path):
    db = QueuedSessionDB()
    db._conn.execute(
        "INSERT INTO session_model_usage VALUES (?,?,?,?,?,?,?,?,?,?,?)",
        ("worker", "gpt-5.6-luna", "openai-codex", "", 2, 10, 7, 0, 0, 1, ""),
    )
    db._conn.commit()
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("HERMES_KANBAN_TASK", "t_runtime")
    monkeypatch.setenv("HERMES_SESSION_ID", "worker")
    monkeypatch.setenv("HERMES_KANBAN_RUN_ID", "1")
    monkeypatch.delenv("HERMES_PROVIDER", raising=False)
    monkeypatch.setattr("agent.account_usage.fetch_account_usage", lambda *args, **kwargs: None)

    class RuntimeAgent:
        provider = None
        model = "gpt-5.6-luna"

    report = _attach_usage_metrics(
        "t_runtime", None, session_db=db, runtime_agent=RuntimeAgent()
    )["usage_metrics"]
    assert report["provider"] == "openai-codex"
    assert report["session"]["total"] == 18
    assert report["unavailable_reason"] == "provider quota fetch failed or credentials unavailable"
    db.close()


def test_stale_unknown_quota_reason_is_replaced_for_supported_provider(monkeypatch, tmp_path):
    store = LifecycleQuotaStore(tmp_path)
    store.record(
        task_id="t1", session_id="s1", run_id=1, phase="end",
        quota={"reason": "unsupported provider: unknown", "fetched_at": 1}, provider="unknown",
    )
    snapshot = AccountUsageSnapshot(
        provider="openai-codex", source="test", fetched_at=datetime.now(timezone.utc),
        windows=(AccountUsageWindow(label="Weekly account window", used_percent=20, duration_seconds=604800),),
    )
    monkeypatch.setattr("agent.account_usage.fetch_account_usage", lambda *args, **kwargs: snapshot)
    _start, end = lifecycle_end_quota(
        task_id="t1", session_id="s1", run_id=1, provider="openai-codex", profile_home=tmp_path,
    )
    assert end is not None
    assert "reason" not in end
    assert end["used_percent"] == 20
