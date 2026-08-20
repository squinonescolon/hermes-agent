"""Serializable, privacy-safe usage reporting shared by CLI surfaces.

This module deliberately keeps local token accounting separate from provider quota.
Provider quota is authoritative and is never inferred from token counts.
"""
from __future__ import annotations

import hashlib
import json
import math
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
            "availability": "available" if used is not None else "unavailable",
        })
    return result


def weekly_window(snapshot: AccountUsageSnapshot | None) -> dict[str, Any] | None:
    """Select the provider's weekly account window without token arithmetic."""
    if not snapshot:
        return None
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
    if (start_reset is None) != (end_reset is None):
        return None
    if start_reset and end_reset and start_reset != end_reset:
        return None
    delta = float(end["used_percent"]) - float(start["used_percent"])
    if delta < 0:
        return None
    return {
        "percentage_points": round(delta, 4),
        "label": "Observed weekly account-window change while this session ran",
        "attributable": False,
        "note": "Not exclusively attributable to this Hermes session.",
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
    report: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "availability": availability,
        "provider": snapshot.provider if snapshot else None,
        "fetched_at": _iso(snapshot.fetched_at) if snapshot else None,
        "plan": snapshot.plan if snapshot else None,
        "windows": normalize_windows(snapshot.windows if snapshot else ()),
        "session": dict(session) if session else None,
        "route_breakdown": [dict(route) for route in route_breakdown],
        "observed_weekly_delta": observed_weekly_delta(start_quota, end_quota, now=now),
        "unavailable_reason": snapshot.unavailable_reason if snapshot else "No provider usage data available",
    }
    return report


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
