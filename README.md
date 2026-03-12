# Futures Backtester

ML-пайплайн для `crypto futures`:

- загрузка исторических данных Binance в `SQLite`
- ETL фич и labels в `parquet`
- обучение `LightGBM` моделей
- execution-aware backtest с `next_open` entry и `triple barrier` exit
- отчёты по сделкам, equity curve и HTML trade charts

## Структура

- [config/data.yaml](c:/Users/amadeus/Desktop/ml-bot/config/data.yaml) — ETL и labeling
- [config/train.yaml](c:/Users/amadeus/Desktop/ml-bot/config/train.yaml) — базовый train
- [config/train_multi_target.yaml](c:/Users/amadeus/Desktop/ml-bot/config/train_multi_target.yaml) — multi-target train
- [config/train_walk_forward.yaml](c:/Users/amadeus/Desktop/ml-bot/config/train_walk_forward.yaml) — walk-forward train
- [config/train_tradeability.yaml](c:/Users/amadeus/Desktop/ml-bot/config/train_tradeability.yaml) — основной tradeability train
- [config/backtest.yaml](c:/Users/amadeus/Desktop/ml-bot/config/backtest.yaml) — общий backtest
- [config/backtest_tradeability_all_all.yaml](c:/Users/amadeus/Desktop/ml-bot/config/backtest_tradeability_all_all.yaml) — основной tradeability backtest

## Setup

### Git Bash

```bash
python -m venv .venv
source .venv/Scripts/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### CMD

```cmd
python -m venv .venv
.venv\Scripts\activate.bat
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## ETL

Собирает свечи, funding, features и labels в `parquet`.

### Git Bash

```bash
python etl.py --config config/data.yaml
```

### CMD

```cmd
python etl.py --config config/data.yaml
```

Артефакт:
- `data/features/features_1h.parquet`

## Train

### Базовый train

Git Bash:

```bash
python train.py --config config/train.yaml
```

CMD:

```cmd
python train.py --config config/train.yaml
```

### Multi-target

Git Bash:

```bash
python train.py --config config/train_multi_target.yaml
```

CMD:

```cmd
python train.py --config config/train_multi_target.yaml
```

### Walk-forward

Git Bash:

```bash
python train.py --config config/train_walk_forward.yaml
```

CMD:

```cmd
python train.py --config config/train_walk_forward.yaml
```

### Основной tradeability train

Git Bash:

```bash
python train.py --config config/train_tradeability.yaml
```

CMD:

```cmd
python train.py --config config/train_tradeability.yaml
```

Артефакты:

- `model.joblib`
- `metadata.json`
- `feature_importance.csv`

## Backtest

### Общий backtest

Git Bash:

```bash
python backtest.py --config config/backtest.yaml
```

CMD:

```cmd
python backtest.py --config config/backtest.yaml
```

### Основной tradeability backtest

Git Bash:

```bash
python backtest.py --config config/backtest_tradeability_all_all.yaml
```

CMD:

```cmd
python backtest.py --config config/backtest_tradeability_all_all.yaml
```

Артефакты backtest:

- `trades.csv`
- `summary.json`
- `equity_curve.csv`
- `pnl_by_symbol.csv`
- `pnl_by_setup_type.csv`
- `selection_buckets.csv`
- `trade_reports/`

## Полный запуск

### Git Bash

```bash
python etl.py --config config/data.yaml
python train.py --config config/train_tradeability.yaml
python backtest.py --config config/backtest_tradeability_all_all.yaml
```

### CMD

```cmd
python etl.py --config config/data.yaml
python train.py --config config/train_tradeability.yaml
python backtest.py --config config/backtest_tradeability_all_all.yaml
```

## Tests

### Git Bash

```bash
python -m pytest tests -q
```

### CMD

```cmd
python -m pytest tests -q
```
