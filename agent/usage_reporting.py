"""Serializable, privacy-safe usage reporting shared by CLI surfaces.

This module deliberately keeps local token accounting separate from provider quota.
Provider quota is authoritative and is never inferred from token counts.
"""
from __future__ import annotations

import hashlib
import json
import math
import sqlite3
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Iterable, Mapping

from agent.account_usage import AccountUsageSnapshot, AccountUsageWindow

SCHEMA_VERSION = 1
DEFAULT_SNAPSHOT_MAX_AGE_SECONDS = 15 * 60


def _iso(value: Any) -> str | None:
    if isinstance(value, datetime):
        return value.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")
    if value is None:
        return None
    return str(value)


def opaque_fingerprint(*parts: Any) -> str | None:
    """Return a short opaque equality key; never return credential material."""
    values = [str(part) for part in parts if part not in (None, "")]
    if not values:
        return None
    return hashlib.sha256("\x1f".join(values).encode()).hexdigest()[:16]


def session_counters_from_agent(agent: Any) -> dict[str, int]:
    """Project active in-memory counters into the shared report schema."""
    names = (
        "input_tokens", "output_tokens", "cache_read_tokens", "cache_write_tokens",
        "reasoning_tokens", "prompt_tokens", "completion_tokens", "total_tokens", "api_calls",
    )
    result = {}
    for name in names:
        value = getattr(agent, f"session_{name}", 0) or 0
        try:
            result[name] = max(0, int(value))
        except (TypeError, ValueError):
            result[name] = 0
    return result


def _bounded_percent(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return None
    return max(0.0, min(100.0, float(value)))


def normalize_windows(windows: Iterable[AccountUsageWindow]) -> list[dict[str, Any]]:
    result = []
    for window in windows:
        used = _bounded_percent(window.used_percent)
        result.append({
            "label": str(window.label),
            "used_percent": used,
            "remaining_percent": (round(100.0 - used, 4) if used is not None else None),
            "reset_at": _iso(window.reset_at),
            "detail": window.detail,
            "duration_seconds": window.duration_seconds,
            "availability": "available" if used is not None else "unavailable",
        })
    return result


def weekly_window(snapshot: AccountUsageSnapshot | None) -> dict[str, Any] | None:
    """Select the provider's weekly account window without token arithmetic."""
    if not snapshot:
        return None
    for window in snapshot.windows:
        if window.duration_seconds == 604800:
            return {
                "used_percent": _bounded_percent(window.used_percent),
                "reset_at": _iso(window.reset_at),
                "fingerprint": snapshot.identity_fingerprint,
            }
    # Preserve support for non-Codex providers and older persisted objects
    # whose labels are the only available duration signal.
    for window in snapshot.windows:
        label = window.label.lower()
        if "weekly" in label or "week" in label or "seven_day" in label:
            return {
                "used_percent": _bounded_percent(window.used_percent),
                "reset_at": _iso(window.reset_at),
                "fingerprint": snapshot.identity_fingerprint,
            }
    return None


def observed_weekly_delta(
    start: Mapping[str, Any] | None,
    end: Mapping[str, Any] | None,
    *,
    now: float | None = None,
    max_age_seconds: int = DEFAULT_SNAPSHOT_MAX_AGE_SECONDS,
) -> dict[str, Any] | None:
    """Return a non-attributable delta only when both snapshots are comparable."""
    if not start or not end:
        return None
    def _valid_reset(value: Any) -> bool:
        return value is None or isinstance(value, str)

    if not _valid_reset(start.get("reset_at")) or not _valid_reset(end.get("reset_at")):
        return None
    now = time.time() if now is None else now
    # Lifecycle snapshots are deliberately stricter than the interactive
    # usage view: only the explicitly identified seven-day provider window is
    # comparable.  Older ad-hoc snapshots without this marker remain
    # readable, but cannot be presented as lifecycle attribution.
    if start.get("duration_seconds") != 604800 or end.get("duration_seconds") != 604800:
        return None
    start_provider = str(start.get("provider") or "").strip().lower()
    end_provider = str(end.get("provider") or "").strip().lower()
    if not start_provider or start_provider != end_provider:
        return None
    start_fetched = start.get("fetched_at")
    end_fetched = end.get("fetched_at")
    if not isinstance(start_fetched, (int, float)) or not isinstance(end_fetched, (int, float)):
        return None
    if not math.isfinite(float(start_fetched)) or not math.isfinite(float(end_fetched)) or end_fetched <= start_fetched:
        return None
    for snapshot in (start, end):
        used = _bounded_percent(snapshot.get("used_percent"))
        fetched = snapshot.get("fetched_at")
        if (
            used is None
            or not isinstance(fetched, (int, float))
            or not math.isfinite(fetched)
            or fetched > now
            or now - fetched > max_age_seconds
        ):
            return None
    if not start.get("fingerprint") or start.get("fingerprint") != end.get("fingerprint"):
        return None
    start_reset = start.get("reset_at")
    end_reset = end.get("reset_at")
    # A missing reset boundary is not an identified account window, even when
    # both responses happen to omit it.
    if not start_reset or not end_reset:
        return None
    if start_reset != end_reset:
        return None
    delta = float(end["used_percent"]) - float(start["used_percent"])
    if delta < 0:
        return None
    return {
        "percentage_points": round(delta, 4),
        "label": "Observed weekly account-window change while this session ran",
        "attributable": False,
        "note": "Approximate/non-attributable: parallel Hermes sessions or external Codex usage may contribute.",
    }


def build_usage_report(
    *,
    snapshot: AccountUsageSnapshot | None,
    session: Mapping[str, Any] | None = None,
    route_breakdown: Iterable[Mapping[str, Any]] = (),
    start_quota: Mapping[str, Any] | None = None,
    end_quota: Mapping[str, Any] | None = None,
    now: float | None = None,
) -> dict[str, Any]:
    """Build the single schema consumed by text and JSON renderers."""
    availability = "unavailable"
    if snapshot:
        availability = "unavailable" if snapshot.unavailable_reason else ("available" if snapshot.windows else "stale")
    normalized_routes = [dict(route) for route in route_breakdown]
    route_providers = {
        str(route.get("provider") or "").strip()
        for route in normalized_routes
        if str(route.get("provider") or "").strip()
    }
    # Quota is optional and provider-authoritative, but its absence must not
    # erase the exact provider observed on persisted model-usage rows.
    report_provider = snapshot.provider if snapshot else None
    if str(report_provider or "").strip().lower() in {"", "unknown"} and len(route_providers) == 1:
        report_provider = next(iter(route_providers))
    report: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "availability": availability,
        "provider": report_provider,
        "fetched_at": _iso(snapshot.fetched_at) if snapshot else None,
        "plan": snapshot.plan if snapshot else None,
        "windows": normalize_windows(snapshot.windows if snapshot else ()),
        "session": dict(session) if session else None,
        "route_breakdown": normalized_routes,
        "observed_weekly_delta": observed_weekly_delta(start_quota, end_quota, now=now),
        "unavailable_reason": snapshot.unavailable_reason if snapshot else "No provider usage data available",
    }
    return report


SUPPORTED_QUOTA_PROVIDERS = frozenset({"openai-codex", "anthropic", "openrouter"})


def session_model_routes(session_db: Any, worker_session_id: str, *, task: str | None = None) -> list[dict[str, Any]]:
    """Read exact persisted per-route counters from an explicit SessionDB.

    This intentionally uses the database connection rather than model-authored
    prose or in-memory counters.  Older state databases simply return an empty
    list, keeping the lifecycle handoff backward compatible.
    """
    conn = getattr(session_db, "_conn", None)
    if conn is None or not worker_session_id:
        return []
    try:
        clauses = ["session_id = ?"]
        params: list[Any] = [worker_session_id]
        if task is not None:
            clauses.append("task = ?")
            params.append(task)
        rows = conn.execute(
            "SELECT model, billing_provider, billing_base_url, api_call_count, "
            "input_tokens, output_tokens, cache_read_tokens, cache_write_tokens, "
            "reasoning_tokens FROM session_model_usage WHERE " + " AND ".join(clauses),
            params,
        ).fetchall()
        # Older dispatcher/model paths persisted the worker's main turn with
        # an empty task dimension even though the lifecycle knows the board
        # task.  Prefer an exact task match, then fall back only to that legacy
        # empty dimension (not every row for the session, which could include
        # title-generation or background-review work).
        if not rows and task is not None:
            rows = conn.execute(
                "SELECT model, billing_provider, billing_base_url, api_call_count, "
                "input_tokens, output_tokens, cache_read_tokens, cache_write_tokens, "
                "reasoning_tokens FROM session_model_usage "
                "WHERE session_id = ? AND (task = '' OR task IS NULL)",
                (worker_session_id,),
            ).fetchall()
    except (sqlite3.Error, AttributeError):
        return []
    result = []
    for row in rows:
        if hasattr(row, "keys"):
            get = row.__getitem__
        else:
            columns = ("model", "billing_provider", "billing_base_url", "api_call_count", "input_tokens", "output_tokens", "cache_read_tokens", "cache_write_tokens", "reasoning_tokens")
            mapped = dict(zip(columns, row))
            get = mapped.__getitem__
        values = {name: int(get(name) or 0) for name in (
            "api_call_count", "input_tokens", "output_tokens", "cache_read_tokens",
            "cache_write_tokens", "reasoning_tokens",
        )}
        values["total_tokens"] = sum(values[name] for name in ("input_tokens", "output_tokens", "cache_read_tokens", "cache_write_tokens", "reasoning_tokens"))
        # The endpoint is an input to the provider client, never a published
        # lifecycle field.  Besides being unnecessary, URLs may contain
        # embedded credentials.
        result.append({
            "model": str(get("model") or "unknown"),
            "provider": str(get("billing_provider") or "unknown"),
            "api_calls": values.pop("api_call_count"),
            **{k.removesuffix("_tokens"): v for k, v in values.items()},
        })
    return result


def aggregate_session_routes(routes: Iterable[Mapping[str, Any]]) -> dict[str, int]:
    """Sum route counters without treating quota percentages as token usage."""
    fields = ("api_calls", "input", "output", "cache_read", "cache_write", "reasoning", "total")
    result = {field: 0 for field in fields}
    for route in routes:
        for field in fields:
            try:
                result[field] += max(0, int(route.get(field, 0) or 0))
            except (TypeError, ValueError):
                continue
    return result


def capture_quota_snapshot(provider: str | None, *, base_url: str | None = None,
                           api_key: str | None = None) -> tuple[AccountUsageSnapshot | None, str | None]:
    """Fetch quota only through the three established provider routes."""
    normalized = str(provider or "").strip().lower()
    if normalized not in SUPPORTED_QUOTA_PROVIDERS:
        return None, (f"unsupported provider: {normalized or 'unknown'}")
    from agent.account_usage import fetch_account_usage
    snapshot = fetch_account_usage(normalized, base_url=base_url, api_key=api_key)
    if snapshot is None:
        return None, "provider quota fetch failed or credentials unavailable"
    return snapshot, snapshot.unavailable_reason


def resolve_lifecycle_route(
    session_db: Any,
    worker_session_id: str,
    *,
    task: str | None = None,
    provider: str | None = None,
    model: str | None = None,
) -> dict[str, str | None]:
    """Resolve the route used by terminal quota reporting from persisted rows.

    The runtime object can be absent or stale by terminal time (notably for
    legacy Kanban workers), so exact task rows and then the safe empty/NULL
    legacy bucket are authoritative.  Runtime values remain a fallback when
    persistence has not happened yet.
    """
    routes = session_model_routes(session_db, worker_session_id, task=task)
    selected = next(
        (route for route in routes if str(route.get("provider") or "").strip().lower() not in {"", "unknown"}),
        routes[0] if routes else {},
    )
    resolved_provider = str(selected.get("provider") or provider or "").strip().lower() or None
    resolved_model = str(selected.get("model") or model or "").strip() or None
    return {"provider": resolved_provider, "model": resolved_model}


def _snapshot_from_lifecycle_quota(
    quota: Mapping[str, Any] | None,
    *,
    provider: str | None,
) -> AccountUsageSnapshot | None:
    """Rehydrate the privacy-safe weekly observation for terminal rendering."""
    if not quota:
        return None
    reason = quota.get("reason")
    used = _bounded_percent(quota.get("used_percent"))
    if used is None:
        return AccountUsageSnapshot(
            provider=provider or "unknown",
            source="lifecycle",
            fetched_at=datetime.now(timezone.utc),
            unavailable_reason=str(reason or "provider quota unavailable")[:200],
        )
    return AccountUsageSnapshot(
        provider=provider or "unknown",
        source="lifecycle",
        fetched_at=datetime.fromtimestamp(float(quota.get("fetched_at") or time.time()), tz=timezone.utc),
        windows=(AccountUsageWindow(label="Weekly account window", used_percent=used, reset_at=quota.get("reset_at")),),
    )


def build_lifecycle_usage_handoff(*, session_db: Any, profile_home: Any = None,
                                  worker_session_id: str, task: str | None = None,
                                  task_started_at: Any = None, run_started_at: Any = None,
                                  ended_at: Any = None, routes: Iterable[Mapping[str, Any]] | None = None,
                                  start_quota: Mapping[str, Any] | None = None,
                                  end_quota: Mapping[str, Any] | None = None,
                                  snapshot: AccountUsageSnapshot | None = None) -> dict[str, Any]:
    """Build the machine-owned payload attached to every terminal handoff."""
    try:
        # Token accounting is intentionally asynchronous.  This is the
        # lifecycle read barrier; without it terminal handoffs under-count.
        session_db.flush_token_counts()
    except (AttributeError, TypeError):
        pass
    persisted = list(routes) if routes is not None else session_model_routes(session_db, worker_session_id, task=task)
    totals = aggregate_session_routes(persisted)
    session = {
        "session_id": worker_session_id,
        "task_id": task,
        "task_started_at": _iso(task_started_at),
        "run_started_at": _iso(run_started_at),
        "ended_at": _iso(ended_at),
        "elapsed_seconds": None,
        **totals,
    }
    try:
        if run_started_at is not None and ended_at is not None:
            session["elapsed_seconds"] = max(0, int(float(ended_at) - float(run_started_at)))
    except (TypeError, ValueError):
        pass
    if snapshot is None:
        resolved = resolve_lifecycle_route(session_db, worker_session_id, task=task)
        snapshot = _snapshot_from_lifecycle_quota(end_quota, provider=resolved["provider"])
    return build_usage_report(
        snapshot=snapshot,
        session=session,
        route_breakdown=persisted,
        start_quota=start_quota,
        end_quota=end_quota,
    )


def render_usage_report(report: Mapping[str, Any]) -> str:
    """Render the report without adding data not present in its JSON schema."""
    lines = [f"Usage ({report.get('availability', 'unavailable')})"]
    session = report.get("session") or {}
    if session.get("total_tokens") is not None:
        lines.append(f"Session tokens: {int(session['total_tokens']):,}")
    provider = report.get("provider") or "unknown"
    lines.append(f"Provider: {provider}")
    for window in report.get("windows") or []:
        used = window.get("used_percent")
        remaining = window.get("remaining_percent")
        if used is None or remaining is None:
            lines.append(f"{window.get('label', 'Account window')}: unavailable")
        else:
            lines.append(f"{window.get('label', 'Account window')}: {used:g}% used / {remaining:g}% remaining")
    delta = report.get("observed_weekly_delta")
    if delta:
        lines.append(f"{delta['label']}: +{delta['percentage_points']:g} percentage points")
        lines.append(f"  {delta['note']}")
    reason = report.get("unavailable_reason")
    if reason and report.get("availability") != "available":
        lines.append(f"Usage data: {reason}")
    routes = report.get("route_breakdown") or []
    if len(routes) > 1:
        lines.append("Route/provider breakdown:")
        for route in routes:
            lines.append(f"  {route.get('provider', 'unknown')}: {int(route.get('total_tokens', 0)):,} session tokens")
    return "\n".join(lines)


def report_json(report: Mapping[str, Any]) -> str:
    return json.dumps(report, sort_keys=True, separators=(",", ":"))


class QuotaSnapshotStore:
    """Persist only quota percentages/timestamps and opaque fingerprints."""

    def __init__(self, path: Any):
        from pathlib import Path

        self.path = Path(path)

    def _read(self) -> dict[str, Any]:
        try:
            value = json.loads(self.path.read_text(encoding="utf-8"))
            return value if isinstance(value, dict) else {}
        except (OSError, ValueError):
            return {}

    def record(self, session_id: str, phase: str, quota: Mapping[str, Any]) -> None:
        if phase not in {"start", "end"}:
            raise ValueError("phase must be start or end")
        data = self._read()
        sessions = data.get("sessions")
        if not isinstance(sessions, dict):
            sessions = {}
            data["sessions"] = sessions
        sessions.setdefault(str(session_id), {})[phase] = {
            "used_percent": _bounded_percent(quota.get("used_percent")),
            "reset_at": quota.get("reset_at"),
            "fingerprint": str(quota.get("fingerprint") or "") or None,
            "fetched_at": quota.get("fetched_at"),
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(self.path.suffix + ".tmp")
        temporary.write_text(json.dumps(data, sort_keys=True), encoding="utf-8")
        temporary.replace(self.path)

    def get(self, session_id: str) -> dict[str, Any]:
        sessions = self._read().get("sessions", {})
        if not isinstance(sessions, dict):
            return {}
        value = sessions.get(str(session_id), {})
        return value if isinstance(value, dict) else {}


class LifecycleQuotaStore:
    """Small profile-local SQLite store for lifecycle quota observations.

    The table is additive and deliberately contains no credential or account
    identifiers beyond an opaque equality fingerprint.
    """

    def __init__(self, profile_home: Any):
        from pathlib import Path
        self.path = Path(profile_home) / "state.db"

    def _connect(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.path)
        conn.execute("""CREATE TABLE IF NOT EXISTS kanban_usage_quota (
            task_id TEXT NOT NULL, session_id TEXT NOT NULL, run_id TEXT NOT NULL,
            phase TEXT NOT NULL, used_percent REAL, reset_at TEXT,
            fetched_at REAL, provider TEXT, base_url TEXT, fingerprint TEXT,
            duration_seconds INTEGER,
            PRIMARY KEY(task_id, session_id, run_id, phase)
        )""")
        columns = {row[1] for row in conn.execute("PRAGMA table_info(kanban_usage_quota)")}
        if "unavailable_reason" not in columns:
            conn.execute("ALTER TABLE kanban_usage_quota ADD COLUMN unavailable_reason TEXT")
        if "duration_seconds" not in columns:
            conn.execute("ALTER TABLE kanban_usage_quota ADD COLUMN duration_seconds INTEGER")
        conn.commit()
        return conn

    def record(self, *, task_id: str, session_id: str, run_id: str | int,
               phase: str, quota: Mapping[str, Any], provider: str | None = None,
               base_url: str | None = None) -> None:
        if phase not in {"start", "end"}:
            raise ValueError("phase must be start or end")
        conn = self._connect()
        try:
            conn.execute("""INSERT OR REPLACE INTO kanban_usage_quota
                (task_id, session_id, run_id, phase, used_percent, reset_at,
                 fetched_at, provider, base_url, fingerprint, unavailable_reason,
                 duration_seconds)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""", (
                    str(task_id), str(session_id), str(run_id), phase,
                    _bounded_percent(quota.get("used_percent")), quota.get("reset_at"),
                    quota.get("fetched_at"), provider, None, quota.get("fingerprint"),
                    quota.get("reason"), quota.get("duration_seconds"),
                ))
            conn.commit()
        finally:
            conn.close()

    def get(self, *, task_id: str, session_id: str, run_id: str | int,
            phase: str | None = None) -> dict[str, Any] | dict[str, dict[str, Any]]:
        """Read lifecycle observations; tolerate pre-feature databases."""
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT phase, used_percent, reset_at, fetched_at, provider, fingerprint, unavailable_reason, duration_seconds "
                "FROM kanban_usage_quota WHERE task_id=? AND session_id=? AND run_id=?",
                (str(task_id), str(session_id), str(run_id)),
            ).fetchall()
        finally:
            conn.close()
        values = {
            str(row[0]): {"used_percent": row[1], "reset_at": row[2],
                         "fetched_at": row[3], "provider": row[4], "fingerprint": row[5],
                         "reason": row[6], "duration_seconds": row[7]}
            for row in rows
        }
        return values.get(phase, {}) if phase else values


def _weekly_mapping(snapshot: AccountUsageSnapshot | None) -> dict[str, Any] | None:
    if not snapshot:
        return None
    # Bind the lifecycle record to the exact selected provider window.  A
    # different weekly window elsewhere in the response must not make an
    # unknown-duration selected window appear weekly.
    selected = next((window for window in snapshot.windows if window.duration_seconds == 604800), None)
    if selected is None:
        return None
    # Keep the lifecycle record self-describing.  In particular, do not allow
    # a future provider response with an unknown duration to become a weekly
    # delta merely because its label happens to contain "week".
    return {
        "used_percent": _bounded_percent(selected.used_percent),
        "reset_at": _iso(selected.reset_at),
        "fingerprint": snapshot.identity_fingerprint,
        "fetched_at": snapshot.fetched_at.timestamp() if snapshot else None,
        "provider": snapshot.provider if snapshot else None,
        "duration_seconds": 604800,
    }


def capture_lifecycle_start(*, task_id: str, session_id: str, run_id: str | int,
                            provider: str | None, base_url: str | None = None,
                            api_key: str | None = None, profile_home: Any = None) -> None:
    """Capture one provider snapshot at worker bootstrap, never poll it."""
    if not session_id or str(provider or "").lower() not in SUPPORTED_QUOTA_PROVIDERS:
        return
    store = LifecycleQuotaStore(profile_home or _default_profile_home())
    if store.get(task_id=task_id, session_id=session_id, run_id=run_id, phase="start"):
        return
    try:
        snapshot, reason = capture_quota_snapshot(provider, base_url=base_url, api_key=api_key)
        value = _weekly_mapping(snapshot) or {"fetched_at": time.time(), "reason": reason or "quota unavailable"}
        store.record(task_id=task_id, session_id=session_id, run_id=run_id,
                     phase="start", quota=value, provider=provider)
    except Exception:
        # Start quota is advisory; worker execution must never fail because a
        # provider endpoint is unavailable.
        return


def _default_profile_home() -> Any:
    from pathlib import Path
    return Path(__import__("os").environ.get("HERMES_HOME") or "~/.hermes").expanduser()


def lifecycle_end_quota(*, task_id: str, session_id: str, run_id: str | int,
                        provider: str | None, base_url: str | None = None,
                        api_key: str | None = None, profile_home: Any = None) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Fetch the end snapshot exactly once and return comparable start/end."""
    store = LifecycleQuotaStore(profile_home or _default_profile_home())
    start = store.get(task_id=task_id, session_id=session_id, run_id=run_id, phase="start") or None
    end = store.get(task_id=task_id, session_id=session_id, run_id=run_id, phase="end") or None
    normalized = str(provider or "").strip().lower()
    if end and normalized in SUPPORTED_QUOTA_PROVIDERS and str(end.get("reason") or "").startswith("unsupported provider:"):
        # A previous bootstrap may have persisted an unknown route before the
        # model row was flushed.  Never let that stale diagnostic mask a
        # supported provider at terminal time.
        end = None
    if end is None:
        try:
            snapshot, reason = capture_quota_snapshot(provider, base_url=base_url, api_key=api_key)
            end = _weekly_mapping(snapshot) or {"fetched_at": time.time(), "reason": reason or "quota unavailable"}
        except Exception as exc:
            end = {"fetched_at": time.time(), "reason": f"quota unavailable: {type(exc).__name__}"}
        store.record(task_id=task_id, session_id=session_id, run_id=run_id,
                     phase="end", quota=end, provider=normalized)
    return start, end
