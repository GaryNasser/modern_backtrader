"""Timeframe parsing and bar resampling.

The public :class:`Timeframe` normalises the many spellings used by data
vendors ("1min", "5m", "day", "1W", ...) into a small set of canonical names.
Resampling is *session aware* for intraday data: A-share bars never cross the
lunch break, and the opening auction bar is folded into the first bucket.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import time as dt_time
import re
from typing import Iterable, Mapping, Sequence

import numpy as np
import pandas as pd


A_SHARE_SESSIONS: tuple[tuple[str, str], ...] = (
    ("09:30", "11:30"),
    ("13:00", "15:00"),
)

_INTRADAY_RE = re.compile(
    r"^(\d+)\s*(min|mins|minute|minutes|m|h|hr|hrs|hour|hours)$",
    re.IGNORECASE,
)
_TIME_RE = re.compile(r"^(\d{1,2}):(\d{2})(?::(\d{2}))?$")

_DEFAULT_AGG: dict[str, str] = {
    "open": "first",
    "high": "max",
    "low": "min",
    "close": "last",
    "volume": "sum",
    "vol": "sum",
    "amount": "sum",
}


@dataclass(frozen=True)
class Timeframe:
    """A canonical bar interval.

    ``minutes`` is set for intraday timeframes and ``None`` otherwise.  ``rank``
    is a rough "size in minutes" used only to reject a target that is finer
    than the base timeframe.
    """

    name: str
    rank: int
    offset: pd.DateOffset | None = None
    minutes: int | None = None

    @property
    def is_intraday(self) -> bool:
        return self.minutes is not None

    @classmethod
    def parse(cls, value: "str | Timeframe") -> "Timeframe":
        if isinstance(value, Timeframe):
            return value
        if not isinstance(value, str):
            raise TypeError(f"timeframe must be a string or Timeframe, got {type(value)!r}")

        raw = value.strip()
        if not raw:
            raise ValueError("timeframe must not be empty")
        low = raw.lower()

        # Uppercase "M"/"Y" are month/year; lowercase "m" is minutes.
        if raw in {"M", "1M", "ME", "1ME", "1Mo"} or low in {"month", "months", "mo", "mos", "me", "1mo", "1me"}:
            return cls("month", 30 * 24 * 60, pd.offsets.MonthEnd())
        if raw in {"Y", "1Y", "YE", "1YE", "1Yo"} or low in {"year", "years", "y", "ye", "1y", "1ye"}:
            return cls("year", 365 * 24 * 60, pd.offsets.YearEnd())
        if low in {"day", "days", "d", "1d"}:
            return cls("day", 24 * 60, pd.offsets.Day())
        if low in {"week", "weeks", "w", "1w"}:
            return cls("week", 7 * 24 * 60, pd.offsets.Week(weekday=4))

        match = _INTRADAY_RE.match(raw)
        if match:
            amount = int(match.group(1))
            unit = match.group(2).lower()
            minutes = amount * 60 if unit.startswith("h") else amount
            if minutes <= 0:
                raise ValueError(f"timeframe must be positive, got {value!r}")
            return cls(f"{minutes}min", minutes, None, minutes)

        raise ValueError(
            f"Unknown timeframe {value!r}. Use day/week/month/year or minute values "
            "such as 1min, 5min, 15min, 30min, 60min (lowercase m = minutes, "
            "uppercase M = month)."
        )

    def fit_from(self, base: "Timeframe") -> bool:
        """Return True when this timeframe can be derived from ``base``."""
        if self == base:
            return True
        if self.is_intraday:
            if not base.is_intraday:
                return False
            return self.minutes % base.minutes == 0 and self.minutes >= base.minutes
        if base.is_intraday:
            return True
        return self.rank >= base.rank

    def __str__(self) -> str:
        return self.name


@dataclass(frozen=True)
class Session:
    start: dt_time
    end: dt_time
    start_minutes: int
    end_minutes: int

    @property
    def length_minutes(self) -> int:
        return self.end_minutes - self.start_minutes


def _parse_time(value: str) -> dt_time:
    match = _TIME_RE.match(str(value).strip())
    if not match:
        raise ValueError(f"Invalid session time {value!r}; expected HH:MM")
    hour, minute = int(match.group(1)), int(match.group(2))
    second = int(match.group(3) or 0)
    return dt_time(hour, minute, second)


def parse_sessions(
    sessions: Sequence[tuple[str, str]] | None,
) -> tuple[Session, ...] | None:
    """Normalise ``(start, end)`` session strings.

    ``None`` means a continuous 24h market.  Sessions must be non-overlapping
    and each end after its start.
    """

    if sessions is None:
        return None
    parsed: list[Session] = []
    for item in sessions:
        if not isinstance(item, (tuple, list)) or len(item) != 2:
            raise ValueError(f"Invalid session {item!r}; expected a (start, end) pair")
        start = _parse_time(item[0])
        end = _parse_time(item[1])
        start_minutes = start.hour * 60 + start.minute
        end_minutes = end.hour * 60 + end.minute
        if end_minutes <= start_minutes:
            raise ValueError(f"Session end must be after start: {item!r}")
        parsed.append(Session(start, end, start_minutes, end_minutes))
    if not parsed:
        raise ValueError("sessions must not be empty; use None for a continuous 24h market")
    parsed.sort(key=lambda s: s.start_minutes)
    for previous, current in zip(parsed, parsed[1:]):
        if current.start_minutes < previous.end_minutes:
            raise ValueError(f"Sessions overlap: {previous} and {current}")
    return tuple(parsed)


def session_mask(index: pd.DatetimeIndex, sessions: tuple[Session, ...]) -> np.ndarray:
    minutes = index.hour.to_numpy() * 60 + index.minute.to_numpy()
    mask = np.zeros(len(index), dtype=bool)
    for session in sessions:
        mask |= (minutes >= session.start_minutes) & (minutes <= session.end_minutes)
    return mask


def filter_sessions(df: pd.DataFrame, sessions: tuple[Session, ...] | None) -> pd.DataFrame:
    if sessions is None or df.empty:
        return df
    mask = session_mask(df.index, sessions)
    if mask.all():
        return df
    return df.loc[mask]


def agg_map(columns: Iterable[str], override: Mapping[str, str] | None = None) -> dict[str, str]:
    """Build a resample aggregation map preserving the input column order."""

    override = dict(override or {})
    out: dict[str, str] = {}
    for column in columns:
        key = str(column)
        lowered = key.lower()
        if key in override:
            out[key] = override[key]
        elif lowered in override:
            out[key] = override[lowered]
        else:
            out[key] = _DEFAULT_AGG.get(lowered, "last")
    return out


def _session_labels(
    index: pd.DatetimeIndex,
    sessions: tuple[Session, ...],
    target_minutes: int,
) -> pd.Series:
    """Map each bar timestamp to the end label of its session bucket.

    A bar at the session start (the 09:30 opening auction) is folded into the
    first bucket, matching common A-share minute-bar conventions.  Bars outside
    all sessions become ``NaT``.
    """

    labels = pd.Series(pd.NaT, index=index, dtype=index.dtype)
    minutes = index.hour.to_numpy() * 60 + index.minute.to_numpy()
    day_starts = index.normalize()

    for session in sessions:
        mask = (minutes >= session.start_minutes) & (minutes <= session.end_minutes)
        if not mask.any():
            continue
        elapsed = minutes[mask] - session.start_minutes
        buckets = np.maximum(0, (elapsed - 1) // target_minutes)
        label_minutes = session.start_minutes + np.minimum(
            (buckets + 1) * target_minutes, session.length_minutes
        )
        values = day_starts[mask] + pd.to_timedelta(label_minutes, unit="m")
        labels.loc[index[mask]] = values

    return labels


def intraday_frame(
    df: pd.DataFrame,
    timeframe: Timeframe,
    sessions: tuple[Session, ...] | None,
    agg: Mapping[str, str],
) -> pd.DataFrame:
    if df.empty:
        return df
    if sessions is None:
        labels = df.index.ceil(f"{timeframe.minutes}min")
    else:
        labels = _session_labels(df.index, sessions, timeframe.minutes)
        labels = labels.dropna()
        df = df.loc[labels.index]
    grouped = df.groupby(labels, sort=True).agg({column: agg[column] for column in df.columns})
    grouped.index.name = df.index.name
    return grouped


def daily_frame(df: pd.DataFrame, agg: Mapping[str, str]) -> pd.DataFrame:
    if df.empty:
        return df
    dates = df.index.normalize()
    grouped = df.groupby(dates, sort=True).agg({column: agg[column] for column in df.columns})
    grouped.index.name = "date"
    return grouped


def _coarsen_frame(
    daily: pd.DataFrame,
    timeframe: Timeframe,
    agg: Mapping[str, str],
) -> pd.DataFrame:
    if daily.empty:
        return daily
    resampled = daily.resample(
        timeframe.offset, label="right", closed="right"
    ).agg({column: agg[column] for column in daily.columns})
    resampled.index = resampled.index.normalize()
    return resampled


def resample_frame(
    df: pd.DataFrame,
    base: Timeframe,
    target: Timeframe,
    sessions: tuple[Session, ...] | None,
    agg: Mapping[str, str],
) -> pd.DataFrame:
    """Derive ``target`` bars from ``base`` bars."""

    if target == base:
        return df
    if target.is_intraday:
        if not base.is_intraday:
            raise ValueError(
                f"Cannot derive intraday timeframe {target} from daily-or-higher base {base}"
            )
        if target.minutes < base.minutes or target.minutes % base.minutes != 0:
            raise ValueError(
                f"Intraday timeframe {target} must be a positive multiple of base {base}"
            )
        if sessions is not None:
            longest = max(session.length_minutes for session in sessions)
            if target.minutes > longest:
                raise ValueError(
                    f"Intraday timeframe {target} is longer than the longest session ({longest}min)"
                )
        return intraday_frame(df, target, sessions, agg)

    if base.is_intraday:
        daily = daily_frame(df, agg)
    else:
        if target.rank < base.rank:
            raise ValueError(f"Cannot derive {target} from coarser base {base}")
        daily = df.copy()
        daily.index = daily.index.normalize()

    if target.name == "day":
        return daily
    return _coarsen_frame(daily, target, agg)


def filter_completed(frame: pd.DataFrame, timeframe: Timeframe, now: pd.Timestamp) -> pd.DataFrame:
    """Keep only bars whose period is strictly before ``now``."""

    if frame.empty:
        return frame
    if timeframe.is_intraday:
        labels = frame.index
        cut = now
    else:
        labels = frame.index.normalize()
        cut = now.normalize()
    return frame.loc[labels < cut]


def period_labels(
    clock: pd.DatetimeIndex,
    timeframe: Timeframe,
    sessions: tuple[Session, ...] | None,
) -> pd.DatetimeIndex:
    """Period end labels representable by ``clock``."""

    if len(clock) == 0:
        return pd.DatetimeIndex([])
    if timeframe.is_intraday:
        if sessions is None:
            labels = pd.DatetimeIndex(clock.ceil(f"{timeframe.minutes}min"))
        else:
            labels = pd.DatetimeIndex(
                _session_labels(clock, sessions, timeframe.minutes).dropna()
            )
        return pd.DatetimeIndex(labels.unique()).sort_values()

    dates = pd.DatetimeIndex(clock.normalize().unique()).sort_values()
    if timeframe.name == "day":
        return dates
    dummy = pd.Series(1.0, index=dates)
    labels = dummy.resample(timeframe.offset, label="right", closed="right").last().index
    return pd.DatetimeIndex(labels.normalize())
