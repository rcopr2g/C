from __future__ import annotations

import math
from collections import defaultdict
from datetime import datetime, timedelta
from typing import Any, Sequence

import numpy as np

from core import Feature, Grid, KNN, Ridge, SEASON_NAMES, between, matrix, metrics

def q1_specs() -> list[Feature]:
    specs = []
    layout = [
        ("FILT_NTU", "滤后浊度", [0, 1, 2, 3, 6], "identity"),
        ("RW_NTU", "原水浊度", [0, 1, 2, 3, 6], "log1p"),
        ("RW_CLR", "原水色度", [0, 1, 3], "log1p"),
        ("RW_FLOW", "原水流量", [0, 1, 3], "identity"),
        ("RW_PH", "原水pH", [0, 1, 3], "identity"),
        ("ALUM", "矾投加量", [0, 1, 3], "identity"),
        ("FRIDE", "矾投加流量", [0, 1, 3], "identity"),
        ("RIVER_LEVEL", "河水水位", [0, 1, 3], "identity"),
        ("CW_WELL_LEVEL", "清水池水位", [0, 1, 3], "identity"),
        ("TW_FLOW", "出厂水流量", [0, 1, 3], "identity"),
        ("CL2", "余氯", [1, 3], "identity"),
        ("CW_PH", "出厂pH", [1, 3], "identity"),
    ]
    for column, group, lags, kind in layout:
        for lag in lags:
            specs.append(Feature(f"{group}_lag{lag * 2}h", column, lag, kind, group))
    return specs


def choose_ridge_alpha(grid: Grid, specs: Sequence[Feature], target: str,
                       train_idx: np.ndarray, val_idx: np.ndarray):
    x_train, y_train = matrix(grid, train_idx, specs), grid.values[target][train_idx]
    x_val, y_val = matrix(grid, val_idx, specs), grid.values[target][val_idx]
    results = []
    for alpha in (0.1, 1.0, 10.0, 100.0, 1000.0):
        model = Ridge(alpha).fit(x_train, y_train)
        results.append({"alpha": alpha, **metrics(y_val, model.predict(x_val))})
    best = min(results, key=lambda r: r["RMSE"] if math.isfinite(r["RMSE"]) else math.inf)
    return float(best["alpha"]), results


def hour_mean_predict(grid: Grid, train_idx: np.ndarray, pred_idx: np.ndarray, target: str):
    buckets = defaultdict(list)
    vals = grid.values[target]
    for i in train_idx:
        if math.isfinite(float(vals[i])):
            buckets[grid.times[i].hour].append(float(vals[i]))
    overall = float(np.nanmean(vals[train_idx]))
    means = {h: float(np.mean(v)) for h, v in buckets.items()}
    return np.array([means.get(grid.times[i].hour, overall) for i in pred_idx])


def q1_analysis(grid: Grid) -> dict[str, Any]:
    specs = q1_specs()
    pre_dec = between(grid, datetime(2025, 1, 1, 7), datetime(2025, 12, 1, 7))
    dec = between(grid, datetime(2025, 12, 1, 7), datetime(2026, 1, 1, 7))
    pre_jan = between(grid, datetime(2025, 1, 1, 7), datetime(2026, 1, 1, 7))
    jan = between(grid, datetime(2026, 1, 1, 7), datetime(2026, 2, 1, 7))
    through_jan = between(grid, datetime(2025, 1, 1, 7), datetime(2026, 2, 1, 7))
    feb = between(grid, datetime(2026, 2, 1, 7), datetime(2026, 3, 1, 7))
    alpha, tuning = choose_ridge_alpha(grid, specs, "NTU", pre_dec, dec)
    x_pre_dec, x_dec = matrix(grid, pre_dec, specs), matrix(grid, dec, specs)
    ridge_tune = Ridge(alpha).fit(x_pre_dec, grid.values["NTU"][pre_dec])
    knn_tune = KNN(25).fit(x_pre_dec, grid.values["NTU"][pre_dec])
    pr_dec, pk_dec = ridge_tune.predict(x_dec), knn_tune.predict(x_dec)
    weight_scores = []
    for w in np.linspace(0, 1, 11):
        weight_scores.append({"ridge_weight": float(w),
            **metrics(grid.values["NTU"][dec], w * pr_dec + (1 - w) * pk_dec)})
    ensemble_weight = min(weight_scores, key=lambda r: r["RMSE"])["ridge_weight"]
    x_train, x_jan = matrix(grid, pre_jan, specs), matrix(grid, jan, specs)
    y_train, y_jan = grid.values["NTU"][pre_jan], grid.values["NTU"][jan]
    ridge_eval = Ridge(alpha).fit(x_train, y_train)
    knn_eval = KNN(25).fit(x_train, y_train)
    pred_ridge, pred_knn = ridge_eval.predict(x_jan), knn_eval.predict(x_jan)
    pred_ensemble = ensemble_weight * pred_ridge + (1 - ensemble_weight) * pred_knn
    persistence = np.array([grid.values["NTU"][i - 1] if i else math.nan for i in jan])
    comparison = [
        {"model": "分时均值基线", **metrics(y_jan, hour_mean_predict(grid, pre_jan, jan, "NTU"))},
        {"model": "一步持久性基线", **metrics(y_jan, persistence)},
        {"model": "正则分布滞后回归", **metrics(y_jan, pred_ridge)},
        {"model": "非线性K近邻", **metrics(y_jan, pred_knn)},
        {"model": "静态集成模型", **metrics(y_jan, pred_ensemble)},
    ]
    base_rmse = metrics(y_jan, pred_ridge)["RMSE"]
    names = [s.name for s in specs] + SEASON_NAMES
    groups = [s.group for s in specs] + ["时间季节"] * 4
    importance = []
    for group in dict.fromkeys(groups):
        cols = [j for j, g in enumerate(groups) if g == group]
        shifted = x_jan.copy()
        shifted[:, cols] = np.roll(shifted[:, cols], 84, axis=0)
        perm_rmse = metrics(y_jan, ridge_eval.predict(shifted))["RMSE"]
        effect = float(np.sum(ridge_eval.beta[cols]))
        importance.append({"factor": group, "rmse_increase": float(perm_rmse - base_rmse),
                           "direction": "正向" if effect > 0 else "负向",
                           "standardized_effect": effect})
    importance.sort(key=lambda r: r["rmse_increase"], reverse=True)
    x_all, y_all = matrix(grid, through_jan, specs), grid.values["NTU"][through_jan]
    ridge_final, knn_final = Ridge(alpha).fit(x_all, y_all), KNN(25).fit(x_all, y_all)
    x_feb = matrix(grid, feb, specs)
    feb_ridge, feb_knn = ridge_final.predict(x_feb), knn_final.predict(x_feb)
    feb_pred = ensemble_weight * feb_ridge + (1 - ensemble_weight) * feb_knn
    q90 = float(np.nanquantile(np.abs(pred_ensemble - y_jan), 0.90))
    pred_by_index = {int(i): float(p) for i, p in zip(feb, feb_pred)}
    feb_positions = {int(idx): pos for pos, idx in enumerate(feb)}
    date_rows = []
    for day in (1, 10, 20):
        start = datetime(2026, 2, day, 7)
        for offset in range(12):
            ts = start + timedelta(hours=2 * offset)
            i, pos = grid.times.index(ts), feb_positions[grid.times.index(ts)]
            p = pred_by_index[i]
            date_rows.append({"operational_day": f"2026-02-{day:02d}", "timestamp": ts,
                "prediction": p, "lower90": max(0.0, p - q90), "upper90": p + q90,
                "ridge": float(feb_ridge[pos]), "knn": float(feb_knn[pos])})
    coefficients = [{"feature": n, "standardized_coefficient": float(b),
                     "raw_coefficient": float(rb)}
                    for n, b, rb in zip(names, ridge_final.beta, ridge_final.raw_beta)]
    coefficients.sort(key=lambda r: abs(r["standardized_coefficient"]), reverse=True)
    return {"alpha": alpha, "tuning": tuning, "ensemble_weight": ensemble_weight,
            "weight_scores": weight_scores, "comparison": comparison,
            "importance": importance, "coefficients": coefficients,
            "intercept": ridge_final.raw_intercept, "interval_abs_error_q90": q90,
            "feb_indices": feb, "feb_predictions": feb_pred, "specified_rows": date_rows,
            "ridge_model": ridge_final, "knn_model": knn_final, "specs": specs}


