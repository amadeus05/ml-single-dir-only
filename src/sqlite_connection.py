from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Iterable

import pandas as pd


KLINE_COLUMNS = [
    "symbol",
    "timeframe",
    "open_time",
    "close_time",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "quote_volume",
    "trade_count",
    "taker_base_volume",
    "taker_quote_volume",
]

FUNDING_RATE_COLUMNS = [
    "symbol",
    "funding_time",
    "funding_rate",
    "mark_price",
]


CREATE_KLINES_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS klines (
    symbol TEXT NOT NULL,
    timeframe TEXT NOT NULL,
    open_time INTEGER NOT NULL,
    close_time INTEGER NOT NULL,
    open REAL NOT NULL,
    high REAL NOT NULL,
    low REAL NOT NULL,
    close REAL NOT NULL,
    volume REAL NOT NULL,
    quote_volume REAL NOT NULL,
    trade_count INTEGER NOT NULL,
    taker_base_volume REAL NOT NULL,
    taker_quote_volume REAL NOT NULL,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(symbol, timeframe, open_time)
);

CREATE INDEX IF NOT EXISTS idx_klines_symbol_tf_open_time
ON klines(symbol, timeframe, open_time);

CREATE TABLE IF NOT EXISTS funding_rates (
    symbol TEXT NOT NULL,
    funding_time INTEGER NOT NULL,
    funding_rate REAL NOT NULL,
    mark_price REAL,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(symbol, funding_time)
);

CREATE INDEX IF NOT EXISTS idx_funding_rates_symbol_time
ON funding_rates(symbol, funding_time);
"""


UPSERT_KLINES_SQL = """
INSERT INTO klines (
    symbol,
    timeframe,
    open_time,
    close_time,
    open,
    high,
    low,
    close,
    volume,
    quote_volume,
    trade_count,
    taker_base_volume,
    taker_quote_volume
)
VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
ON CONFLICT(symbol, timeframe, open_time) DO UPDATE SET
    close_time = excluded.close_time,
    open = excluded.open,
    high = excluded.high,
    low = excluded.low,
    close = excluded.close,
    volume = excluded.volume,
    quote_volume = excluded.quote_volume,
    trade_count = excluded.trade_count,
    taker_base_volume = excluded.taker_base_volume,
    taker_quote_volume = excluded.taker_quote_volume,
    updated_at = CURRENT_TIMESTAMP;
"""

UPSERT_FUNDING_RATES_SQL = """
INSERT INTO funding_rates (
    symbol,
    funding_time,
    funding_rate,
    mark_price
)
VALUES (?, ?, ?, ?)
ON CONFLICT(symbol, funding_time) DO UPDATE SET
    funding_rate = excluded.funding_rate,
    mark_price = excluded.mark_price,
    updated_at = CURRENT_TIMESTAMP;
"""


class SQLiteKlinesRepository:
    def __init__(self, database_path: str | Path) -> None:
        self.database_path = Path(database_path)
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database_path)
        connection.row_factory = sqlite3.Row
        return connection

    def _initialize(self) -> None:
        with self._connect() as connection:
            connection.execute("PRAGMA journal_mode = WAL;")
            connection.execute("PRAGMA synchronous = NORMAL;")
            connection.executescript(CREATE_KLINES_TABLE_SQL)
            connection.commit()

    def upsert_klines(self, rows: Iterable[dict]) -> int:
        payload = [
            (
                row["symbol"],
                row["timeframe"],
                int(row["open_time"]),
                int(row["close_time"]),
                float(row["open"]),
                float(row["high"]),
                float(row["low"]),
                float(row["close"]),
                float(row["volume"]),
                float(row["quote_volume"]),
                int(row["trade_count"]),
                float(row["taker_base_volume"]),
                float(row["taker_quote_volume"]),
            )
            for row in rows
        ]

        if not payload:
            return 0

        with self._connect() as connection:
            connection.executemany(UPSERT_KLINES_SQL, payload)
            connection.commit()

        return len(payload)

    def read_klines(
        self,
        symbol: str,
        timeframe: str,
        start_ms: int,
        end_ms: int,
    ) -> pd.DataFrame:
        query = """
        SELECT
            symbol,
            timeframe,
            open_time,
            close_time,
            open,
            high,
            low,
            close,
            volume,
            quote_volume,
            trade_count,
            taker_base_volume,
            taker_quote_volume
        FROM klines
        WHERE symbol = ?
          AND timeframe = ?
          AND open_time >= ?
          AND open_time < ?
        ORDER BY open_time ASC
        """

        with self._connect() as connection:
            frame = pd.read_sql_query(
                query,
                connection,
                params=(symbol, timeframe, int(start_ms), int(end_ms)),
            )

        if frame.empty:
            return frame

        float_columns = [
            "open",
            "high",
            "low",
            "close",
            "volume",
            "quote_volume",
            "taker_base_volume",
            "taker_quote_volume",
        ]
        int_columns = ["open_time", "close_time", "trade_count"]

        for column in float_columns:
            frame[column] = frame[column].astype(float)
        for column in int_columns:
            frame[column] = frame[column].astype("int64")

        return frame

    def upsert_funding_rates(self, rows: Iterable[dict]) -> int:
        payload = [
            (
                row["symbol"],
                int(row["funding_time"]),
                float(row["funding_rate"]),
                float(row["mark_price"]) if row.get("mark_price") is not None else None,
            )
            for row in rows
        ]

        if not payload:
            return 0

        with self._connect() as connection:
            connection.executemany(UPSERT_FUNDING_RATES_SQL, payload)
            connection.commit()

        return len(payload)

    def read_funding_rates(
        self,
        symbol: str,
        start_ms: int,
        end_ms: int,
    ) -> pd.DataFrame:
        query = """
        SELECT
            symbol,
            funding_time,
            funding_rate,
            mark_price
        FROM funding_rates
        WHERE symbol = ?
          AND funding_time >= ?
          AND funding_time < ?
        ORDER BY funding_time ASC
        """

        with self._connect() as connection:
            frame = pd.read_sql_query(
                query,
                connection,
                params=(symbol, int(start_ms), int(end_ms)),
            )

        if frame.empty:
            return frame

        frame["funding_time"] = frame["funding_time"].astype("int64")
        frame["funding_rate"] = frame["funding_rate"].astype(float)
        frame["mark_price"] = frame["mark_price"].astype(float)
        return frame

    def count_klines(self, symbol: str, timeframe: str, start_ms: int, end_ms: int) -> int:
        query = """
        SELECT COUNT(*)
        FROM klines
        WHERE symbol = ?
          AND timeframe = ?
          AND open_time >= ?
          AND open_time < ?
        """

        with self._connect() as connection:
            cursor = connection.execute(
                query,
                (symbol, timeframe, int(start_ms), int(end_ms)),
            )
            result = cursor.fetchone()

        return int(result[0]) if result is not None else 0

    def get_open_time_bounds(
        self,
        symbol: str,
        timeframe: str,
        start_ms: int,
        end_ms: int,
    ) -> tuple[int | None, int | None]:
        query = """
        SELECT MIN(open_time), MAX(open_time)
        FROM klines
        WHERE symbol = ?
          AND timeframe = ?
          AND open_time >= ?
          AND open_time < ?
        """

        with self._connect() as connection:
            cursor = connection.execute(
                query,
                (symbol, timeframe, int(start_ms), int(end_ms)),
            )
            result = cursor.fetchone()

        if result is None:
            return None, None

        min_open_time = result[0]
        max_open_time = result[1]
        return (
            int(min_open_time) if min_open_time is not None else None,
            int(max_open_time) if max_open_time is not None else None,
        )

    def count_funding_rates(self, symbol: str, start_ms: int, end_ms: int) -> int:
        query = """
        SELECT COUNT(*)
        FROM funding_rates
        WHERE symbol = ?
          AND funding_time >= ?
          AND funding_time < ?
        """

        with self._connect() as connection:
            cursor = connection.execute(
                query,
                (symbol, int(start_ms), int(end_ms)),
            )
            result = cursor.fetchone()

        return int(result[0]) if result is not None else 0

    def get_funding_time_bounds(
        self,
        symbol: str,
        start_ms: int,
        end_ms: int,
    ) -> tuple[int | None, int | None]:
        query = """
        SELECT MIN(funding_time), MAX(funding_time)
        FROM funding_rates
        WHERE symbol = ?
          AND funding_time >= ?
          AND funding_time < ?
        """

        with self._connect() as connection:
            cursor = connection.execute(
                query,
                (symbol, int(start_ms), int(end_ms)),
            )
            result = cursor.fetchone()

        if result is None:
            return None, None

        min_funding_time = result[0]
        max_funding_time = result[1]
        return (
            int(min_funding_time) if min_funding_time is not None else None,
            int(max_funding_time) if max_funding_time is not None else None,
        )
