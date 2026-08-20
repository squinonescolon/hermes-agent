"""`hermes usage` non-interactive usage report."""
from __future__ import annotations

from typing import Callable


def build_usage_parser(subparsers, *, cmd_usage: Callable) -> None:
    parser = subparsers.add_parser(
        "usage",
        help="Show local session tokens and provider account quota",
        description="Show locally attributable session tokens separately from provider-authoritative quota.",
    )
    parser.add_argument("--json", action="store_true", help="Emit the serializable report schema as JSON")
    parser.add_argument("--session", help="Session ID or unique prefix (default: latest persisted session)")
    parser.set_defaults(func=cmd_usage)
