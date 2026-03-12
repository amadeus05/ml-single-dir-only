from __future__ import annotations

import json
import re
import shutil
from pathlib import Path
from typing import Mapping

import pandas as pd


DEFAULT_LIGHTWEIGHT_CHARTS_CDN = (
    "https://unpkg.com/lightweight-charts/dist/lightweight-charts.standalone.production.js"
)


class TradeChartReporter:
    def __init__(
        self,
        output_dir: str | Path,
        *,
        lookback_bars: int = 1500,
        overwrite: bool = True,
        cdn_url: str = DEFAULT_LIGHTWEIGHT_CHARTS_CDN,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.lookback_bars = int(lookback_bars)
        self.cdn_url = str(cdn_url)
        if overwrite and self.output_dir.exists():
            shutil.rmtree(self.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def build_symbol_slice(
        self,
        candles: pd.DataFrame,
        *,
        symbol: str,
        end_timestamp: str | pd.Timestamp,
    ) -> pd.DataFrame:
        end_ts = pd.Timestamp(end_timestamp)
        if end_ts.tzinfo is None:
            end_ts = end_ts.tz_localize("UTC")
        else:
            end_ts = end_ts.tz_convert("UTC")

        symbol_candles = candles.loc[candles["symbol"] == symbol].copy()
        symbol_candles["timestamp"] = pd.to_datetime(symbol_candles["timestamp"], utc=True)
        symbol_candles = symbol_candles.loc[symbol_candles["timestamp"] <= end_ts].copy()
        symbol_candles = symbol_candles.sort_values("timestamp").tail(self.lookback_bars)
        return symbol_candles.reset_index(drop=True)

    def write_trade_report(
        self,
        candles: pd.DataFrame,
        trade: Mapping[str, object],
        *,
        report_index: int,
    ) -> Path:
        required_columns = {"timestamp", "open", "high", "low", "close"}
        missing_columns = sorted(required_columns - set(candles.columns))
        if missing_columns:
            raise ValueError(f"Candles are missing required columns: {missing_columns}")

        chart_candles = candles.copy()
        chart_candles["timestamp"] = pd.to_datetime(chart_candles["timestamp"], utc=True)
        chart_candles = chart_candles.sort_values("timestamp")

        symbol = str(trade["symbol"])
        entry_timestamp = self._normalize_timestamp(trade["entry_timestamp"])
        exit_bar_timestamp = self._normalize_timestamp(
            trade.get("exit_bar_timestamp") or trade["exit_timestamp"]
        )
        exit_timestamp = self._normalize_timestamp(trade["exit_timestamp"])

        candle_payload = [
            {
                "time": self._chart_time(ts),
                "open": float(row["open"]),
                "high": float(row["high"]),
                "low": float(row["low"]),
                "close": float(row["close"]),
            }
            for ts, row in zip(chart_candles["timestamp"], chart_candles.to_dict("records"))
        ]

        volume_payload: list[dict[str, object]] = []
        if "volume" in chart_candles.columns:
            for ts, row in zip(chart_candles["timestamp"], chart_candles.to_dict("records")):
                volume_payload.append(
                    {
                        "time": self._chart_time(ts),
                        "value": float(row["volume"]),
                        "color": "#16a34a" if float(row["close"]) >= float(row["open"]) else "#dc2626",
                    }
                )

        entry_price = float(trade["entry_price"])
        exit_price = float(trade["exit_price"])
        stop_price = float(trade["stop_price"])
        take_profit_price = float(trade["take_profit_price"])
        exit_reason = str(trade["exit_reason"])

        markers = [
            {
                "time": self._chart_time(entry_timestamp),
                "position": "belowBar",
                "color": "#16a34a",
                "shape": "arrowUp",
                "text": "ENTRY",
            },
            {
                "time": self._chart_time(exit_bar_timestamp),
                "position": "aboveBar" if exit_reason != "sl" else "belowBar",
                "color": "#16a34a" if exit_reason == "tp" else "#dc2626" if exit_reason == "sl" else "#f59e0b",
                "shape": "circle",
                "text": exit_reason.upper(),
            },
        ]

        trade_path = [
            {"time": self._chart_time(entry_timestamp), "value": entry_price},
            {"time": self._chart_time(exit_bar_timestamp), "value": exit_price},
        ]

        title = (
            f"{entry_timestamp.strftime('%Y-%m-%d %H:%M')} | {str(trade['direction']).upper()} "
            f"{symbol} | {exit_reason.upper()}"
        )

        meta_rows = [
            ("Direction", str(trade["direction"]).upper()),
            ("Setup", str(trade.get("setup_type", "none"))),
            ("Signal", self._format_timestamp(trade.get("signal_timestamp"))),
            ("Entry", self._format_timestamp(trade["entry_timestamp"])),
            ("Exit", self._format_timestamp(trade["exit_timestamp"])),
            ("Entry Price", self._format_number(entry_price)),
            ("Take Profit", self._format_number(take_profit_price)),
            ("Stop Loss", self._format_number(stop_price)),
            ("Exit Price", self._format_number(exit_price)),
            ("Exit Reason", exit_reason),
            ("Prob", self._format_number(trade.get("pred_primary"))),
            ("Pred MFE ATR", self._format_number(trade.get("pred_secondary"))),
            ("Selection Score", self._format_number(trade.get("selection_score"))),
            ("Pnl", self._format_signed_number(trade.get("pnl"))),
            ("Net Return", self._format_signed_pct(trade.get("net_return"))),
            ("Realized ATR", self._format_number(trade.get("realized_return_atr"))),
            ("Threshold P", self._format_number(trade.get("min_probability"))),
            ("Threshold MFE", self._format_number(trade.get("min_predicted_return"))),
        ]

        html = self._render_html(
            title=title,
            symbol=symbol,
            candle_payload=candle_payload,
            volume_payload=volume_payload,
            markers=markers,
            trade_path=trade_path,
            entry_price=entry_price,
            stop_price=stop_price,
            take_profit_price=take_profit_price,
            exit_reason=exit_reason,
            meta_rows=meta_rows,
        )

        filename = (
            f"{report_index:04d}_"
            f"{entry_timestamp.strftime('%Y%m%d_%H%M')}_"
            f"{self._slugify(symbol)}_"
            f"{self._slugify(exit_reason)}.html"
        )
        output_path = self.output_dir / filename
        output_path.write_text(html, encoding="utf-8")
        return output_path

    def _render_html(
        self,
        *,
        title: str,
        symbol: str,
        candle_payload: list[dict[str, object]],
        volume_payload: list[dict[str, object]],
        markers: list[dict[str, object]],
        trade_path: list[dict[str, object]],
        entry_price: float,
        stop_price: float,
        take_profit_price: float,
        exit_reason: str,
        meta_rows: list[tuple[str, str]],
    ) -> str:
        meta_rows_html = "\n".join(
            f"<tr><th>{label}</th><td>{value}</td></tr>" for label, value in meta_rows
        )
        exit_color = "#16a34a" if exit_reason == "tp" else "#dc2626" if exit_reason == "sl" else "#f59e0b"

        return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>{title}</title>
  <script src="{self.cdn_url}"></script>
  <style>
    :root {{
      --bg: #0b1220;
      --panel: #121a2b;
      --panel-2: #0f1728;
      --text: #e5edf7;
      --muted: #94a3b8;
      --border: #1f2a44;
      --green: #16a34a;
      --red: #dc2626;
      --amber: #f59e0b;
      --blue: #2563eb;
      --purple: #7c3aed;
    }}
    body {{
      margin: 0;
      font-family: Consolas, "Courier New", monospace;
      background: radial-gradient(circle at top, #162036 0%, var(--bg) 55%);
      color: var(--text);
    }}
    .page {{
      max-width: 1520px;
      margin: 0 auto;
      padding: 24px;
    }}
    .header {{
      display: flex;
      justify-content: space-between;
      align-items: flex-start;
      gap: 24px;
      margin-bottom: 20px;
    }}
    .title {{
      margin: 0 0 6px;
      font-size: 26px;
      font-weight: 700;
    }}
    .subtitle {{
      color: var(--muted);
      margin: 0;
    }}
    .badge {{
      border-radius: 999px;
      padding: 10px 16px;
      background: {exit_color};
      color: white;
      font-weight: 700;
      align-self: center;
    }}
    .layout {{
      display: grid;
      grid-template-columns: minmax(0, 1fr) 360px;
      gap: 18px;
    }}
    .panel {{
      background: linear-gradient(180deg, rgba(18,26,43,0.97), rgba(11,18,32,0.97));
      border: 1px solid var(--border);
      border-radius: 18px;
      box-shadow: 0 16px 48px rgba(0, 0, 0, 0.28);
      overflow: hidden;
    }}
    .panel-header {{
      padding: 14px 18px;
      border-bottom: 1px solid var(--border);
      font-weight: 700;
      letter-spacing: 0.04em;
      color: var(--muted);
      text-transform: uppercase;
      font-size: 12px;
    }}
    #chart {{
      height: 820px;
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 13px;
    }}
    th, td {{
      padding: 10px 14px;
      border-bottom: 1px solid rgba(148, 163, 184, 0.12);
      text-align: left;
      vertical-align: top;
    }}
    th {{
      color: var(--muted);
      width: 46%;
      font-weight: 600;
    }}
    td {{
      color: var(--text);
    }}
    .legend {{
      display: grid;
      gap: 10px;
      padding: 16px 18px 18px;
      border-top: 1px solid var(--border);
      color: var(--muted);
      font-size: 12px;
    }}
    .legend-row {{
      display: flex;
      align-items: center;
      gap: 10px;
    }}
    .swatch {{
      width: 12px;
      height: 12px;
      border-radius: 3px;
      display: inline-block;
      flex: 0 0 auto;
    }}
    @media (max-width: 1100px) {{
      .layout {{
        grid-template-columns: 1fr;
      }}
      #chart {{
        height: 620px;
      }}
    }}
  </style>
</head>
<body>
  <div class="page">
    <div class="header">
      <div>
        <h1 class="title">{title}</h1>
        <p class="subtitle">Lightweight Charts report for {symbol}</p>
      </div>
      <div class="badge">{exit_reason.upper()}</div>
    </div>
    <div class="layout">
      <div class="panel">
        <div class="panel-header">Price Action</div>
        <div id="chart"></div>
        <div class="legend">
          <div class="legend-row"><span class="swatch" style="background: var(--blue)"></span> Entry line</div>
          <div class="legend-row"><span class="swatch" style="background: var(--green)"></span> Take profit line</div>
          <div class="legend-row"><span class="swatch" style="background: var(--red)"></span> Stop loss line</div>
          <div class="legend-row"><span class="swatch" style="background: var(--purple)"></span> Trade path</div>
        </div>
      </div>
      <div class="panel">
        <div class="panel-header">Trade Metadata</div>
        <table>
          <tbody>
            {meta_rows_html}
          </tbody>
        </table>
      </div>
    </div>
  </div>
  <script>
    const candleData = {json.dumps(candle_payload, ensure_ascii=False)};
    const volumeData = {json.dumps(volume_payload, ensure_ascii=False)};
    const markers = {json.dumps(markers, ensure_ascii=False)};
    const tradePath = {json.dumps(trade_path, ensure_ascii=False)};

    const container = document.getElementById('chart');
    const chart = LightweightCharts.createChart(container, {{
      autoSize: true,
      layout: {{
        background: {{ color: '#0f1728' }},
        textColor: '#dbe4f0',
      }},
      grid: {{
        vertLines: {{ color: 'rgba(148,163,184,0.10)' }},
        horzLines: {{ color: 'rgba(148,163,184,0.10)' }},
      }},
      rightPriceScale: {{
        borderColor: 'rgba(148,163,184,0.24)',
      }},
      timeScale: {{
        borderColor: 'rgba(148,163,184,0.24)',
        timeVisible: true,
        secondsVisible: false,
      }},
      crosshair: {{
        mode: 0,
      }},
    }});

    const candleSeries = typeof chart.addCandlestickSeries === 'function'
      ? chart.addCandlestickSeries({{
          upColor: '#16a34a',
          downColor: '#dc2626',
          wickUpColor: '#16a34a',
          wickDownColor: '#dc2626',
          borderVisible: false,
        }})
      : chart.addSeries(LightweightCharts.CandlestickSeries, {{
          upColor: '#16a34a',
          downColor: '#dc2626',
          wickUpColor: '#16a34a',
          wickDownColor: '#dc2626',
          borderVisible: false,
        }});
    candleSeries.setData(candleData);

    if (volumeData.length > 0) {{
      const volumeSeries = typeof chart.addHistogramSeries === 'function'
        ? chart.addHistogramSeries({{
            priceScaleId: '',
            priceFormat: {{ type: 'volume' }},
            color: '#334155',
          }})
        : chart.addSeries(LightweightCharts.HistogramSeries, {{
            priceScaleId: '',
            priceFormat: {{ type: 'volume' }},
            color: '#334155',
          }});
      volumeSeries.setData(volumeData);
      volumeSeries.priceScale().applyOptions({{
        scaleMargins: {{
          top: 0.82,
          bottom: 0,
        }},
      }});
    }}

    const tradeLine = typeof chart.addLineSeries === 'function'
      ? chart.addLineSeries({{
          color: '#7c3aed',
          lineWidth: 2,
          crosshairMarkerVisible: true,
          lastValueVisible: false,
          priceLineVisible: false,
        }})
      : chart.addSeries(LightweightCharts.LineSeries, {{
          color: '#7c3aed',
          lineWidth: 2,
          crosshairMarkerVisible: true,
          lastValueVisible: false,
          priceLineVisible: false,
        }});
    tradeLine.setData(tradePath);

    candleSeries.createPriceLine({{
      price: {entry_price},
      color: '#2563eb',
      lineWidth: 2,
      lineStyle: 0,
      axisLabelVisible: true,
      title: 'ENTRY',
    }});
    candleSeries.createPriceLine({{
      price: {take_profit_price},
      color: '#16a34a',
      lineWidth: 2,
      lineStyle: 2,
      axisLabelVisible: true,
      title: 'TP',
    }});
    candleSeries.createPriceLine({{
      price: {stop_price},
      color: '#dc2626',
      lineWidth: 2,
      lineStyle: 2,
      axisLabelVisible: true,
      title: 'SL',
    }});

    if (typeof LightweightCharts.createSeriesMarkers === 'function') {{
      LightweightCharts.createSeriesMarkers(candleSeries, markers);
    }} else if (typeof candleSeries.setMarkers === 'function') {{
      candleSeries.setMarkers(markers);
    }}

    chart.timeScale().fitContent();
  </script>
</body>
</html>
"""

    @staticmethod
    def _format_timestamp(value: object) -> str:
        if value is None:
            return "-"
        ts = pd.Timestamp(value)
        if ts.tzinfo is None:
            ts = ts.tz_localize("UTC")
        else:
            ts = ts.tz_convert("UTC")
        return ts.strftime("%Y-%m-%d %H:%M UTC")

    @staticmethod
    def _normalize_timestamp(value: object) -> pd.Timestamp:
        ts = pd.Timestamp(value)
        if ts.tzinfo is None:
            return ts.tz_localize("UTC")
        return ts.tz_convert("UTC")

    @staticmethod
    def _chart_time(value: object) -> int:
        ts = pd.Timestamp(value)
        if ts.tzinfo is None:
            ts = ts.tz_localize("UTC")
        else:
            ts = ts.tz_convert("UTC")
        return int(ts.timestamp())

    @staticmethod
    def _format_number(value: object, digits: int = 4) -> str:
        if value is None or value == "":
            return "-"
        try:
            return f"{float(value):.{digits}f}"
        except (TypeError, ValueError):
            return str(value)

    @staticmethod
    def _format_signed_number(value: object, digits: int = 4) -> str:
        if value is None or value == "":
            return "-"
        try:
            numeric = float(value)
        except (TypeError, ValueError):
            return str(value)
        sign = "+" if numeric >= 0 else ""
        return f"{sign}{numeric:.{digits}f}"

    @staticmethod
    def _format_signed_pct(value: object, digits: int = 3) -> str:
        if value is None or value == "":
            return "-"
        try:
            numeric = float(value) * 100.0
        except (TypeError, ValueError):
            return str(value)
        sign = "+" if numeric >= 0 else ""
        return f"{sign}{numeric:.{digits}f}%"

    @staticmethod
    def _slugify(value: str) -> str:
        return re.sub(r"[^A-Za-z0-9_\-]+", "_", value).strip("_") or "trade"
