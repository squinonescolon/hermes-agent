"""Hermetic coverage for runtime Kanban usage lifecycle handoffs."""

import json
import sqlite3

from agent.usage_reporting import (
    LifecycleQuotaStore,
    build_lifecycle_usage_handoff,
    observed_weekly_delta,
)
from gateway.kanban_watchers import render_kanban_usage_metrics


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


def test_delta_requires_same_identity_reset_and_fresh_snapshots():
    base = {"used_percent": 20, "reset_at": "same", "fingerprint": "opaque"}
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
