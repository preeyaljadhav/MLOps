# Logging Lab – Preeyal Jadhav

Completed version of the Logging Lab (`Experiment_Tracking_Labs/Logging_Labs`), with fixes to the original code and two added features. All work is in `Starter_PreeyalJadhav.ipynb`; the professor's original `Starter.ipynb` is unchanged.

## Fixes to the original code
- **Section 6:** added `force=True` to `basicConfig`. Without it, the call was silently ignored because logging was already configured in section 2, so nothing was written to `app.log`.
- **Section 8:** added `logger.propagate = False`. Messages from `my_module` were also passed up to the root logger, which printed every message twice.
- **Last cell:** fixed the typo "noccurred".

## Feature 1 – Log rotation
Uses `RotatingFileHandler` so the log file starts fresh once it reaches a size limit, and only the 3 most recent old files are kept. The demo writes 100 messages with a tiny 1 KB limit, and only 4 files remain (`rotating.log` plus `.1` to `.3`), proving older files are deleted automatically. This keeps logs from filling up the disk on a long-running server.

## Feature 2 – Separate error log
One logger with two handlers: `all.log` receives every message, while `errors.log` only accepts ERROR and CRITICAL. A small simulated ML pipeline logs one message at each level, and the notebook prints both files to show the split. Both files also rotate, reusing Feature 1. This mirrors real setups where alerts and on-call engineers watch only the error log.

## How to run
1. Create a virtual environment and install the Jupyter kernel: `python3 -m venv .venv`, `source .venv/bin/activate`, `pip install ipykernel`
2. Open `Starter_PreeyalJadhav.ipynb`, select the `.venv` kernel, and click **Run All**.

No accounts, API keys or extra libraries are needed; everything uses Python's built-in `logging` module. Log files are created when the notebook runs and are not committed to the repo; the notebook outputs show their contents.