from __future__ import annotations

import math
from datetime import datetime
from typing import Any, Sequence

import numpy as np

from core import Feature, Grid, Ridge, SEASON_NAMES, between, matrix, metrics
from question1 import choose_ridge_alpha


def q2_specs() -> list[Feature]:
    specs = [Feature(f"滤后浊度_lag{lag * 2}h", "FILT_NTU", lag, "identity",
                     "滤后浊度自回归") for lag in (1, 2, 3, 6)]
    for col, group, kind in [("RW_NTU", "原水浊度", "log1p"),
                             ("RW_PH", "原水pH", "identity"),
                             ("ALUM", "矾投加量", "identity"),
                             ("RW_FLOW", "原水流量", "identity")]:
        for lag in (0, 1, 2, 3):
            specs.append(Feature(f"{group}_lag{lag * 2}h", col, lag, kind, group))
    return specs


def q2_analysis(grid: Grid) -> dict[str, Any]:
    specs = q2_specs()
    pre_dec = between(grid, datetime(2025, 1, 1, 7), datetime(2025, 12, 1, 7))
    dec = between(grid, datetime(2025, 12, 1, 7), datetime(2026, 1, 1, 7))
    pre_jan = between(grid, datetime(2025, 1, 1, 7), datetime(2026, 1, 1, 7))
    jan = between(grid, datetime(2026, 1, 1, 7), datetime(2026, 2, 1, 7))
    through_jan = between(grid, datetime(2025, 1, 1, 7), datetime(2026, 2, 1, 7))
    alpha, tuning = choose_ridge_alpha(grid, specs, "FILT_NTU", pre_dec, dec)
    eval_model = Ridge(alpha).fit(matrix(grid, pre_jan, specs), grid.values["FILT_NTU"][pre_jan])
    pred = eval_model.predict(matrix(grid, jan, specs))
    validation = metrics(grid.values["FILT_NTU"][jan], pred)
    final_model = Ridge(alpha).fit(matrix(grid, through_jan, specs),
                                   grid.values["FILT_NTU"][through_jan])
    names = [s.name for s in specs] + SEASON_NAMES
    lag_rows, rng = [], np.random.default_rng(202603)
    x_all, y_all = matrix(grid, through_jan, specs), grid.values["FILT_NTU"][through_jan]
    for group in ("原水浊度", "原水pH", "矾投加量", "原水流量"):
        cols = [j for j, s in enumerate(specs) if s.group == group]
        weights = np.abs(final_model.beta[cols])
        lags_h = np.array([specs[j].lag * 2 for j in cols], float)
        eff = float(np.dot(weights, lags_h) / weights.sum()) if weights.sum() else math.nan
        peak = float(lags_h[int(np.argmax(weights))])
        cumulative, boot_eff, boot_cum = float(np.sum(final_model.beta[cols])), [], []
        starts = np.arange(0, max(1, len(through_jan) - 84))
        for _ in range(120):
            sampled = []
            while len(sampled) < len(through_jan):
                s = int(rng.choice(starts))
                sampled.extend(range(s, min(s + 84, len(through_jan))))
            sampled = np.array(sampled[:len(through_jan)], dtype=int)
            bm = Ridge(alpha).fit(x_all[sampled], y_all[sampled])
            bw = np.abs(bm.beta[cols])
            if bw.sum():
                boot_eff.append(float(np.dot(bw, lags_h) / bw.sum()))
            boot_cum.append(float(np.sum(bm.beta[cols])))
        lag_rows.append({"variable": group, "peak_lag_h": peak, "effective_lag_h": eff,
            "lag_ci90_low": float(np.quantile(boot_eff, 0.05)),
            "lag_ci90_high": float(np.quantile(boot_eff, 0.95)),
            "cumulative_standardized_effect": cumulative,
            "effect_ci90_low": float(np.quantile(boot_cum, 0.05)),
            "effect_ci90_high": float(np.quantile(boot_cum, 0.95)),
            "direction": "正向" if cumulative > 0 else "负向"})
    coefficients = [{"feature": n, "standardized_coefficient": float(b),
                     "raw_coefficient": float(rb)}
                    for n, b, rb in zip(names, final_model.beta, final_model.raw_beta)]
    return {"alpha": alpha, "tuning": tuning, "validation": validation,
            "lags": lag_rows, "coefficients": coefficients,
            "intercept": final_model.raw_intercept, "model": final_model,
            "specs": specs, "jan_indices": jan, "jan_predictions": pred}

# Question 3: physically constrained clear-well state plus residual data model.
