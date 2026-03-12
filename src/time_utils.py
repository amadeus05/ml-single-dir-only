from __future__ import annotations

from datetime import timezone

import pandas as pd


TIMEFRAME_MULTIPLIERS_MS = {
    "m": 60_000,
    "h": 3_600_000,
    "d": 86_400_000,
    "w": 604_800_000,
}


def timeframe_to_milliseconds(timeframe: str) -> int:
    if len(timeframe) < 2:
        raise ValueError(f"Unsupported timeframe: {timeframe}")

    unit = timeframe[-1]
    value = timeframe[:-1]

    if unit not in TIMEFRAME_MULTIPLIERS_MS or not value.isdigit():
        raise ValueError(f"Unsupported timeframe: {timeframe}")

    return int(value) * TIMEFRAME_MULTIPLIERS_MS[unit]


def parse_config_timestamp(value: str, *, end_of_day: bool) -> pd.Timestamp:
    timestamp = pd.Timestamp(value)

    if timestamp.tzinfo is None:
        timestamp = timestamp.tz_localize(timezone.utc)
    else:
        timestamp = timestamp.tz_convert(timezone.utc)

    if end_of_day and len(value) == 10:
        timestamp = timestamp + pd.Timedelta(days=1)

    return timestamp


def align_timestamp(timestamp: pd.Timestamp, timeframe_ms: int, *, mode: str) -> pd.Timestamp:
    if mode not in {"floor", "ceil"}:
        raise ValueError("mode must be either 'floor' or 'ceil'")

    value_ms = int(timestamp.value // 1_000_000)

    if mode == "floor":
        aligned_ms = value_ms - (value_ms % timeframe_ms)
    else:
        remainder = value_ms % timeframe_ms
        aligned_ms = value_ms if remainder == 0 else value_ms + (timeframe_ms - remainder)

    return pd.Timestamp(aligned_ms, unit="ms", tz="UTC")
