from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Sequence

import numpy as np

import xlsxwriter


ROOT = Path(__file__).resolve().parent
WORKSPACE = ROOT.parent
PROJECT = WORKSPACE.parent
OUT = WORKSPACE / "outputs"
DATA_2025 = WORKSPACE / "data" / "raw" / "2025"
DATA_2026 = WORKSPACE / "data" / "raw" / "2026"

COLS = [
    "RIVER_LEVEL", "RW_PUMP_DUTY", "RW_FLOW", "RW_NTU", "RW_CLR",
    "RW_PH", "FILT_NTU", "CW_WELL_LEVEL", "CW_PH", "NTU", "CW_CLR",
    "CL2", "FRIDE", "ALUM", "TW_PUMP_DUTY", "TW_FLOW", "ML18_LEVEL",
    "ML18_FLOW", "REMARKS",
]

HEADER_MAP = {
    "RIVER LEVEL": "RIVER_LEVEL",
    "R/W PUMP DUTY": "RW_PUMP_DUTY",
    "R/W FLOW": "RW_FLOW",
    "R/W NTU": "RW_NTU",
    "R/W CLR": "RW_CLR",
    "R/W PH": "RW_PH",
    "FILT. NTU": "FILT_NTU",
    "C/W WELL LEVEL": "CW_WELL_LEVEL",
    "PH": "CW_PH",
    "NTU": "NTU",
    "CLR": "CW_CLR",
    "CL2": "CL2",
    "F/RIDE": "FRIDE",
    "ALUM": "ALUM",
    "T/W PUMP DUTY": "TW_PUMP_DUTY",
    "T/W FLOW": "TW_FLOW",
    "18ML LEVEL": "ML18_LEVEL",
    "18ML FLOW": "ML18_FLOW",
    "REMARKS": "REMARKS",
}

MONTHS_2025 = {
    "Jan": 1, "Feb": 2, "Mar": 3, "Apr": 4, "May": 5, "Jun": 6,
    "July": 7, "Aug": 8, "Sep": 9, "Oct": 10, "Nov": 11, "Dec": 12,
}


@dataclass
class Row:
    timestamp: datetime
    values: dict[str, Any]
    source: str
    operational_day: str

@dataclass
class Grid:
    times: list[datetime]
    values: dict[str, np.ndarray]
    source_present: np.ndarray


def make_grid(rows: Sequence[Row]) -> Grid:
    start, end = rows[0].timestamp, rows[-1].timestamp
    times, t = [], rows[0].timestamp
    while t <= end:
        times.append(t)
        t += timedelta(hours=2)
    lookup = {r.timestamp: r for r in rows}
    values = {c: np.full(len(times), np.nan, dtype=float) for c in COLS if c != "REMARKS"}
    present = np.zeros(len(times), dtype=bool)
    for i, ts in enumerate(times):
        row = lookup.get(ts)
        if row:
            present[i] = True
            for c in values:
                values[c][i] = row.values[c]
    return Grid(times, values, present)


def between(grid: Grid, start: datetime, end: datetime) -> np.ndarray:
    return np.array([i for i, t in enumerate(grid.times) if start <= t < end], dtype=int)


def metrics(y: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    y, pred = np.asarray(y, float), np.asarray(pred, float)
    mask = np.isfinite(y) & np.isfinite(pred)
    y, pred = y[mask], pred[mask]
    if not len(y):
        return {"n": 0, "RMSE": math.nan, "MAE": math.nan, "R2": math.nan}
    err = pred - y
    ss_res, centered = float(np.dot(err, err)), y - y.mean()
    ss_tot = float(np.dot(centered, centered))
    return {"n": int(len(y)), "RMSE": float(math.sqrt(np.mean(err * err))),
            "MAE": float(np.mean(np.abs(err))),
            "R2": float(1 - ss_res / ss_tot) if ss_tot > 0 else math.nan}


class Ridge:
    def __init__(self, alpha: float = 10.0):
        self.alpha = alpha

    def fit(self, x: np.ndarray, y: np.ndarray) -> "Ridge":
        x, y = np.asarray(x, float), np.asarray(y, float)
        x, y = x[np.isfinite(y)], y[np.isfinite(y)]
        self.median = np.nanmedian(x, axis=0)
        self.median = np.where(np.isfinite(self.median), self.median, 0.0)
        xx = np.where(np.isfinite(x), x, self.median)
        self.mean, self.std = xx.mean(axis=0), xx.std(axis=0)
        self.std = np.where(self.std > 1e-12, self.std, 1.0)
        z = (xx - self.mean) / self.std
        self.y_mean = float(y.mean())
        gram = z.T @ z
        self.beta = np.linalg.solve(gram + np.eye(gram.shape[0]) * self.alpha,
                                    z.T @ (y - self.y_mean))
        self.raw_beta = self.beta / self.std
        self.raw_intercept = float(self.y_mean - np.dot(self.raw_beta, self.mean))
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, float)
        xx = np.where(np.isfinite(x), x, self.median)
        return self.y_mean + ((xx - self.mean) / self.std) @ self.beta


class KNN:
    def __init__(self, k: int = 25):
        self.k = k

    def fit(self, x: np.ndarray, y: np.ndarray) -> "KNN":
        mask = np.isfinite(y)
        x, y = np.asarray(x, float)[mask], np.asarray(y, float)[mask]
        self.median = np.nanmedian(x, axis=0)
        self.median = np.where(np.isfinite(self.median), self.median, 0.0)
        xx = np.where(np.isfinite(x), x, self.median)
        self.mean, self.std = xx.mean(axis=0), xx.std(axis=0)
        self.std = np.where(self.std > 1e-12, self.std, 1.0)
        self.x, self.y = (xx - self.mean) / self.std, y
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        xx = np.where(np.isfinite(x), x, self.median)
        z, result = (xx - self.mean) / self.std, np.empty(len(xx))
        k = min(self.k, len(self.y))
        for i, row in enumerate(z):
            d = np.sum((self.x - row) ** 2, axis=1)
            idx = np.argpartition(d, k - 1)[:k]
            weights = 1.0 / (d[idx] + 1e-6)
            result[i] = float(np.dot(weights, self.y[idx]) / weights.sum())
        return result


@dataclass(frozen=True)
class Feature:
    name: str
    column: str
    lag: int = 0
    transform: str = "identity"
    group: str = ""


def transformed(value: float, kind: str) -> float:
    if not math.isfinite(value):
        return math.nan
    return math.log1p(max(0.0, value)) if kind == "log1p" else value


def seasonal_values(t: datetime) -> list[float]:
    ha = 2 * math.pi * t.hour / 24
    ya = 2 * math.pi * (t.timetuple().tm_yday - 1) / 365.25
    return [math.sin(ha), math.cos(ha), math.sin(ya), math.cos(ya)]


SEASON_NAMES = ["时刻_sin", "时刻_cos", "季节_sin", "季节_cos"]


def matrix(grid: Grid, indices: Sequence[int], specs: Sequence[Feature]) -> np.ndarray:
    result = np.full((len(indices), len(specs) + 4), np.nan)
    for r, i in enumerate(indices):
        for j, spec in enumerate(specs):
            k = i - spec.lag
            if k >= 0:
                result[r, j] = transformed(float(grid.values[spec.column][k]), spec.transform)
        result[r, len(specs):] = seasonal_values(grid.times[i])
    return result


