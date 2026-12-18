"""Explicit strategy identities shared by live and offline readers."""

import re


def validate_strategy_ids(entries):
    """Reject ambiguous IDs before opening models, journals or exchange connections."""
    seen = set()
    for entry in entries:
        key = entry.get("strategy_id")
        if not isinstance(key, str) or not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", key):
            raise ValueError("Each strategy requires a valid strategy_id")
        if key in seen:
            raise ValueError(f"Duplicate strategy_id: {key}")
        seen.add(key)


def display_name(symbol, interval, venue, model_hash):
    return f"{str(symbol).upper()}-{interval}-{str(venue).lower()}-{model_hash}"


def spec_for_trace(specs, trace_strategy_id):
    """Match a stable captured identity without any venue discovery."""
    exact = [spec for spec in specs if spec.strategy_id == trace_strategy_id]
    if len(exact) != 1:
        raise ValueError(f"No unique configured strategy matches trace: {trace_strategy_id}")
    return exact[0]
