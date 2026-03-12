from __future__ import annotations

import logging
import time
from datetime import datetime, timezone

import httpx

try:
    from src.time_utils import timeframe_to_milliseconds
except ModuleNotFoundError:  # pragma: no cover - script execution fallback
    from time_utils import timeframe_to_milliseconds


class BinanceFuturesKlinesService:
    def __init__(
        self,
        base_url: str,
        *,
        request_limit: int = 1500,
        min_request_delay_seconds: float = 0.25,
        request_timeout_seconds: float = 30.0,
        max_retries: int = 5,
        client: httpx.Client | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.request_limit = request_limit
        self.min_request_delay_seconds = min_request_delay_seconds
        self.request_timeout_seconds = request_timeout_seconds
        self.max_retries = max_retries
        self.logger = logger or logging.getLogger(__name__)
        self._owns_client = client is None
        self._client = client or httpx.Client(base_url=self.base_url, timeout=self.request_timeout_seconds)

    def __enter__(self) -> "BinanceFuturesKlinesService":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def fetch_klines(
        self,
        symbol: str,
        timeframe: str,
        start_ms: int,
        end_ms: int,
    ) -> list[dict]:
        if end_ms <= start_ms:
            return []

        timeframe_ms = timeframe_to_milliseconds(timeframe)
        rows: list[dict] = []
        next_start_ms = int(start_ms)
        chunk_number = 1

        while next_start_ms < end_ms:
            params = {
                "symbol": symbol,
                "interval": timeframe,
                "limit": self.request_limit,
                "startTime": next_start_ms,
                "endTime": end_ms,
            }
            response = self._request_with_retries("/fapi/v1/klines", params)
            payload = response.json()

            if not payload:
                self.logger.info(
                    "No more klines for %s %s starting from %s",
                    symbol,
                    timeframe,
                    self._format_ms(next_start_ms),
                )
                break

            parsed_batch = [
                self._parse_kline(symbol=symbol, timeframe=timeframe, payload_row=row)
                for row in payload
                if int(row[0]) < end_ms
            ]

            if not parsed_batch:
                break

            self._validate_batch(parsed_batch, timeframe_ms, expected_start_ms=next_start_ms)

            self.logger.info(
                "Loading %s %s chunk %s: %s -> %s (%s candles)",
                symbol,
                timeframe,
                chunk_number,
                self._format_ms(parsed_batch[0]["open_time"]),
                self._format_ms(parsed_batch[-1]["open_time"]),
                len(parsed_batch),
            )

            rows.extend(parsed_batch)

            last_open_time = parsed_batch[-1]["open_time"]
            next_batch_start_ms = last_open_time + timeframe_ms
            if next_batch_start_ms <= next_start_ms:
                raise RuntimeError(
                    f"Non-increasing pagination for {symbol} {timeframe}: "
                    f"{next_batch_start_ms} <= {next_start_ms}"
                )

            if next_batch_start_ms >= end_ms or len(parsed_batch) < self.request_limit:
                break

            self._sleep_after_success(response)
            next_start_ms = next_batch_start_ms
            chunk_number += 1

        return rows

    def fetch_funding_rates(
        self,
        symbol: str,
        start_ms: int,
        end_ms: int,
    ) -> list[dict]:
        if end_ms <= start_ms:
            return []

        rows: list[dict] = []
        next_start_ms = int(start_ms)
        chunk_number = 1
        limit = min(self.request_limit, 1000)

        while next_start_ms < end_ms:
            params = {
                "symbol": symbol,
                "limit": limit,
                "startTime": next_start_ms,
                "endTime": end_ms,
            }
            response = self._request_with_retries("/fapi/v1/fundingRate", params)
            payload = response.json()

            if not payload:
                self.logger.info(
                    "No more funding history for %s starting from %s",
                    symbol,
                    self._format_ms(next_start_ms),
                )
                break

            parsed_batch = [
                self._parse_funding_rate(symbol=symbol, payload_row=row)
                for row in payload
                if int(row["fundingTime"]) < end_ms
            ]

            if not parsed_batch:
                break

            self.logger.info(
                "Loading %s funding chunk %s: %s -> %s (%s rows)",
                symbol,
                chunk_number,
                self._format_ms(parsed_batch[0]["funding_time"]),
                self._format_ms(parsed_batch[-1]["funding_time"]),
                len(parsed_batch),
            )

            rows.extend(parsed_batch)

            last_funding_time = parsed_batch[-1]["funding_time"]
            next_batch_start_ms = last_funding_time + 1
            if next_batch_start_ms <= next_start_ms:
                raise RuntimeError(
                    f"Non-increasing funding pagination for {symbol}: "
                    f"{next_batch_start_ms} <= {next_start_ms}"
                )

            if next_batch_start_ms >= end_ms or len(parsed_batch) < limit:
                break

            self._sleep_after_success(response)
            next_start_ms = next_batch_start_ms
            chunk_number += 1

        return rows

    def _request_with_retries(self, path: str, params: dict) -> httpx.Response:
        last_error: Exception | None = None

        for attempt in range(1, self.max_retries + 1):
            try:
                response = self._client.get(path, params=params)

                if response.status_code in {418, 429}:
                    delay = self._retry_delay_seconds(response, attempt)
                    self.logger.warning(
                        "Binance rate limit hit (status=%s). Sleeping %.2fs before retry %s/%s.",
                        response.status_code,
                        delay,
                        attempt,
                        self.max_retries,
                    )
                    time.sleep(delay)
                    continue

                if response.status_code >= 500:
                    delay = self._retry_delay_seconds(response, attempt)
                    self.logger.warning(
                        "Binance temporary error (status=%s). Sleeping %.2fs before retry %s/%s.",
                        response.status_code,
                        delay,
                        attempt,
                        self.max_retries,
                    )
                    time.sleep(delay)
                    continue

                response.raise_for_status()
                return response
            except httpx.HTTPError as error:
                last_error = error
                delay = min(2.0 * attempt, 10.0)
                self.logger.warning(
                    "HTTP error while requesting Binance klines: %s. Sleeping %.2fs before retry %s/%s.",
                    error,
                    delay,
                    attempt,
                    self.max_retries,
                )
                time.sleep(delay)

        raise RuntimeError("Failed to fetch klines from Binance after retries") from last_error

    def _retry_delay_seconds(self, response: httpx.Response, attempt: int) -> float:
        retry_after = response.headers.get("Retry-After")
        if retry_after is not None:
            try:
                return max(float(retry_after), self.min_request_delay_seconds)
            except ValueError:
                pass

        return max(self.min_request_delay_seconds, min(2.0 * attempt, 10.0))

    def _sleep_after_success(self, response: httpx.Response) -> None:
        used_weight = 0
        header_value = response.headers.get("x-mbx-used-weight-1m")
        if header_value is not None:
            try:
                used_weight = int(header_value)
            except ValueError:
                used_weight = 0

        delay = self.min_request_delay_seconds
        if used_weight >= 1_100:
            delay = max(delay, 1.0)
        elif used_weight >= 900:
            delay = max(delay, 0.5)

        time.sleep(delay)

    def _validate_batch(self, batch: list[dict], timeframe_ms: int, expected_start_ms: int) -> None:
        first_open_time = batch[0]["open_time"]
        if first_open_time < expected_start_ms:
            raise RuntimeError(
                f"Received candle earlier than requested: {first_open_time} < {expected_start_ms}"
            )

        previous_open_time = None
        for row in batch:
            open_time = row["open_time"]
            if previous_open_time is not None and open_time - previous_open_time != timeframe_ms:
                raise RuntimeError(
                    "Detected non-contiguous klines in Binance response: "
                    f"{previous_open_time} -> {open_time} is not {timeframe_ms} ms"
                )
            previous_open_time = open_time

    def _parse_kline(self, symbol: str, timeframe: str, payload_row: list) -> dict:
        return {
            "symbol": symbol,
            "timeframe": timeframe,
            "open_time": int(payload_row[0]),
            "open": float(payload_row[1]),
            "high": float(payload_row[2]),
            "low": float(payload_row[3]),
            "close": float(payload_row[4]),
            "volume": float(payload_row[5]),
            "close_time": int(payload_row[6]),
            "quote_volume": float(payload_row[7]),
            "trade_count": int(payload_row[8]),
            "taker_base_volume": float(payload_row[9]),
            "taker_quote_volume": float(payload_row[10]),
        }

    def _parse_funding_rate(self, symbol: str, payload_row: dict) -> dict:
        mark_price = payload_row.get("markPrice")
        return {
            "symbol": symbol,
            "funding_time": int(payload_row["fundingTime"]),
            "funding_rate": float(payload_row["fundingRate"]),
            "mark_price": (
                float(mark_price) if mark_price not in {None, ""} else None
            ),
        }

    def _format_ms(self, value_ms: int) -> str:
        return datetime.fromtimestamp(value_ms / 1000, tz=timezone.utc).isoformat()
