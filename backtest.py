from __future__ import annotations

import subprocess
import sys


def _is_blocked_numpy_import(error: ImportError) -> bool:
    message = str(error)
    return "Unable to import required dependency numpy" in message or "_umath_linalg" in message


def _is_missing_backtest_dependency(error: ImportError) -> bool:
    message = str(error)
    markers = [
        "No module named 'joblib'",
        "No module named 'lightgbm'",
        "No module named 'sklearn'",
        "No module named 'pandas'",
        "No module named 'numpy'",
        "No module named 'yaml'",
    ]
    return any(marker in message for marker in markers)


def _run_with_fallback_python() -> int:
    base_python = getattr(sys, "_base_executable", None)
    if not base_python or base_python == sys.executable:
        return 1

    print(
        "Active virtualenv cannot import numpy; retrying with base Python:",
        base_python,
        file=sys.stderr,
    )
    completed = subprocess.run([base_python, __file__, *sys.argv[1:]], check=False)
    return int(completed.returncode)


def main() -> None:
    try:
        from src.backtest import main as backtest_main
    except ImportError as error:
        if _is_blocked_numpy_import(error) or _is_missing_backtest_dependency(error):
            raise SystemExit(_run_with_fallback_python())
        raise

    backtest_main()


if __name__ == "__main__":
    main()
