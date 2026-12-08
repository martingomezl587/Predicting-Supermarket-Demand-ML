"""Shared helpers for every notebook in the Favorita promotion-forecasting project.

One copy of this file is used by all notebooks, so everybody splits data, and saves forecasts, in exactly
the same way. See docs/ARCHITECTURE.md for the data contracts these functions enforce.

    from project_utils import load_outputs, origin_view, save_forecasts
    P = load_outputs()                                   # panel, meta, fdict, windows, config
    for w in P.windows.itertuples():
        history, future_X, future_y, stats = origin_view(P.panel, w.cutoff, P.fdict)
        ...                                              # fit on history, predict with future_X
    save_forecasts(forecasts_df, model="lightgbm", variant="default", P=P)
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

HORIZON = 16
SHORT_HISTORY = 180
QUANTILES = (0.025, 0.1, 0.25, 0.5, 0.75, 0.9, 0.975)          # optional quantile columns q_0.025 ... q_0.975
QUANTILE_COLS = [f"q_{q}" for q in QUANTILES]
FORECAST_KEYS = ["unique_id", "ds", "window", "model", "variant"]


def find_outputs(out_dir: str | Path | None = None) -> Path:
    """Locate the outputs/ folder: explicit path, ./outputs, or an attached Kaggle dataset."""
    if out_dir is not None:
        return Path(out_dir)
    if Path("outputs/panel.parquet").exists():
        return Path("outputs")
    hits = list(Path("/kaggle/input").rglob("panel.parquet")) if Path("/kaggle/input").exists() else []
    if hits:
        return hits[0].parent
    raise FileNotFoundError("outputs/ not found: pass out_dir=... or attach the project's Kaggle dataset.")


def load_outputs(out_dir: str | Path | None = None) -> SimpleNamespace:
    """Load everything Notebook 1 produced. Returns an object with .panel, .meta, .fdict, .windows, .config, .out_dir."""
    out = find_outputs(out_dir)
    config = json.loads((out / "windows.json").read_text())
    windows = pd.DataFrame(config["windows"])
    for c in ["cutoff", "start", "end"]:
        windows[c] = pd.to_datetime(windows[c])
    return SimpleNamespace(panel=pd.read_parquet(out / "panel.parquet"),
                           meta=pd.read_parquet(out / "series_meta.parquet"),
                           fdict=pd.read_csv(out / "feature_dictionary.csv"),
                           windows=windows, config=config, out_dir=out)


def columns_by_role(fdict: pd.DataFrame, role: str) -> list[str]:
    """Column names with a given role: id, target, known_future, past_only, static, flag, segment, evaluation."""
    return fdict.loc[fdict.role == role, "feature"].tolist()


def origin_view(panel: pd.DataFrame, cutoff, fdict: pd.DataFrame,
                horizon: int = HORIZON, short_history: int = SHORT_HISTORY):
    """Split the panel at a forecast origin without leakage.

    Returns
    -------
    history  : all columns, rows with ds <= cutoff                 -> what a model may learn from
    future_X : next `horizon` days, ONLY known-future + static cols -> what a model may know about the future
    future_y : true sales of those days (+ weight, promo phase)     -> for scoring only
    stats    : one row per series, computed from history only (history_days, y_mean, y_std, mase_scale, history_tier)
    """
    known_future, static = columns_by_role(fdict, "known_future"), columns_by_role(fdict, "static")
    cutoff = pd.Timestamp(cutoff)
    history = panel[panel.ds <= cutoff]
    future = panel[(panel.ds > cutoff) & (panel.ds <= cutoff + pd.Timedelta(days=horizon))]
    future_X = future[["unique_id", "ds"] + known_future + static]
    future_y = future[["unique_id", "ds", "y", "eval_weight", "promo_phase"]]

    h = history.groupby("unique_id", observed=True)
    stats = pd.DataFrame({
        "history_days": h.ds.size(),
        "y_mean": h.y.mean(),
        "y_std": h.y.std(),
        "mase_scale": (history.y - h.y.shift(7)).abs().groupby(history.unique_id, observed=True).mean(),
    })
    stats["history_tier"] = np.where(stats.history_days < short_history, "short", "long")

    # leakage guards: fail loudly instead of silently producing optimistic results
    assert history.ds.max() <= cutoff
    leaked = (set(columns_by_role(fdict, "past_only")) | set(columns_by_role(fdict, "target"))) & set(future_X.columns)
    assert not leaked, f"leakage: {leaked} in future_X"
    return history, future_X, future_y, stats


def validate_forecasts(fc: pd.DataFrame, P: SimpleNamespace) -> None:
    """Check a forecast table against the shared format (docs/ARCHITECTURE.md §4). Raises on any problem."""
    missing = [c for c in FORECAST_KEYS + ["yhat"] if c not in fc.columns]
    assert not missing, f"missing columns: {missing}"
    extra = set(fc.columns) - set(FORECAST_KEYS + ["yhat"] + QUANTILE_COLS)
    assert not extra, f"unexpected columns: {extra} (allowed quantiles: {QUANTILE_COLS})"
    assert fc[["yhat"] + [c for c in QUANTILE_COLS if c in fc]].notna().all().all(), "NaN forecasts"
    assert (fc.yhat >= 0).all(), "negative forecasts: clip to 0 (sales cannot be negative)"
    assert not fc.duplicated(FORECAST_KEYS).any(), "duplicate rows for the same series/day/window"
    n_series = P.panel.unique_id.nunique()
    for w in P.windows.itertuples():
        part = fc[fc.window == w.window]
        if part.empty:
            continue                                         # a model may skip windows while in development
        assert part.ds.between(w.start, w.end).all(), f"{w.window}: dates outside {w.start:%Y-%m-%d}..{w.end:%Y-%m-%d}"
        assert len(part) == n_series * HORIZON, f"{w.window}: expected {n_series * HORIZON} rows, got {len(part)}"
    q = [c for c in QUANTILE_COLS if c in fc]
    if len(q) > 1:
        assert (np.diff(fc[q].to_numpy(), axis=1) >= -1e-9).all(), "quantiles must increase: q_0.1 <= q_0.5 <= q_0.9"


def save_forecasts(fc: pd.DataFrame, model: str, variant: str, P: SimpleNamespace) -> Path:
    """Validate and save forecasts to outputs/forecasts/<model>__<variant>.parquet."""
    fc = fc.assign(model=model, variant=variant)
    fc["ds"] = pd.to_datetime(fc["ds"])
    validate_forecasts(fc, P)
    path = Path(P.out_dir) / "forecasts" if not str(P.out_dir).startswith("/kaggle/input") else Path("/kaggle/working/forecasts")
    path.mkdir(parents=True, exist_ok=True)
    file = path / f"{model}__{variant}.parquet"
    fc[FORECAST_KEYS + ["yhat"] + [c for c in QUANTILE_COLS if c in fc]].to_parquet(file, index=False)
    return file
