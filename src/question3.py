from __future__ import annotations

import math
from collections import defaultdict
from datetime import datetime, timedelta
from typing import Any

import numpy as np

from core import Grid, Ridge, SEASON_NAMES, between, matrix, metrics, seasonal_values, transformed

def filled(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, float)
    good = np.isfinite(values)
    if not good.any():
        return np.zeros(len(values))
    return np.interp(np.arange(len(values)), np.flatnonzero(good), values[good])


def tank_state(grid: Grid, alpha: float, delay: int) -> np.ndarray:
    filt = filled(grid.values["FILT_NTU"])
    flow = filled(grid.values["TW_FLOW"])
    positive = flow[np.isfinite(flow) & (flow > 0)]
    median_flow = float(np.median(positive)) if len(positive) else 1.0
    state = np.empty(len(filt))
    state[0] = filt[0]
    for i in range(1, len(filt)):
        q_ratio = max(0.2, min(3.0, flow[i] / median_flow))
        retain = alpha ** q_ratio
        source = filt[max(0, i - delay)]
        state[i] = retain * state[i - 1] + (1 - retain) * source
    return state


HYBRID_EXOG_NAMES = [
    "等效清水池状态", "等效清水池状态_lag2h", "滤后浊度", "滤后浊度_lag2h",
    "log原水浊度", "log原水浊度_lag2h", "log原水浊度_lag6h",
    "原水流量", "原水流量_lag2h", "矾投加量", "矾投加量_lag2h",
    "原水pH", "原水pH_lag2h", "清水池水位", "出厂水流量",
] + SEASON_NAMES
Y_LAGS = (1, 2, 3, 6)


def hybrid_row(grid: Grid, i: int, y_work: np.ndarray, state: np.ndarray,
               include_y: bool) -> np.ndarray:
    def v(col: str, lag: int = 0, log: bool = False) -> float:
        k = i - lag
        if k < 0:
            return math.nan
        value = float(grid.values[col][k])
        return transformed(value, "log1p" if log else "identity")

    row = []
    if include_y:
        row.extend(float(y_work[i - lag]) if i >= lag else math.nan for lag in Y_LAGS)
    row.extend([
        float(state[i]), float(state[i - 1]) if i else float(state[i]),
        v("FILT_NTU"), v("FILT_NTU", 1),
        v("RW_NTU", log=True), v("RW_NTU", 1, True), v("RW_NTU", 3, True),
        v("RW_FLOW"), v("RW_FLOW", 1), v("ALUM"), v("ALUM", 1),
        v("RW_PH"), v("RW_PH", 1), v("CW_WELL_LEVEL"), v("TW_FLOW"),
        *seasonal_values(grid.times[i]),
    ])
    return np.asarray(row, float)


def hybrid_matrix(grid: Grid, indices: Sequence[int], y_values: np.ndarray,
                  state: np.ndarray, include_y: bool) -> np.ndarray:
    return np.vstack([hybrid_row(grid, int(i), y_values, state, include_y) for i in indices])


def simulate_hybrid(grid: Grid, indices: Sequence[int], state: np.ndarray,
                    dynamic_model: Ridge, static_model: Ridge, weight: float,
                    y_seed: np.ndarray | None = None) -> np.ndarray:
    y_work = np.asarray(grid.values["NTU"] if y_seed is None else y_seed, float).copy()
    output = []
    for i0 in indices:
        i = int(i0)
        dynamic = float(dynamic_model.predict(hybrid_row(grid, i, y_work, state, True)[None, :])[0])
        static = float(static_model.predict(hybrid_row(grid, i, y_work, state, False)[None, :])[0])
        value = max(0.0, min(5.0, weight * dynamic + (1 - weight) * static))
        y_work[i] = value
        output.append(value)
    return np.asarray(output)


def q3_analysis(grid: Grid, q2: dict[str, Any]) -> dict[str, Any]:
    y = grid.values["NTU"]
    pre_dec = between(grid, datetime(2025, 1, 1, 7), datetime(2025, 12, 1, 7))
    dec = between(grid, datetime(2025, 12, 1, 7), datetime(2026, 1, 1, 7))
    pre_jan = between(grid, datetime(2025, 1, 1, 7), datetime(2026, 1, 1, 7))
    jan = between(grid, datetime(2026, 1, 1, 7), datetime(2026, 2, 1, 7))
    through_jan = between(grid, datetime(2025, 1, 1, 7), datetime(2026, 2, 1, 7))
    feb = between(grid, datetime(2026, 2, 1, 7), datetime(2026, 3, 1, 7))

    search = []
    for alpha in (0.30, 0.50, 0.65, 0.75, 0.85, 0.92, 0.97):
        for delay in range(5):
            state = tank_state(grid, alpha, delay)
            dynamic = Ridge(10.0).fit(hybrid_matrix(grid, pre_dec, y, state, True), y[pre_dec])
            static = Ridge(10.0).fit(hybrid_matrix(grid, pre_dec, y, state, False), y[pre_dec])
            seed = y.copy()
            seed[dec] = np.nan
            for weight in (0.0, 0.25, 0.50, 0.75, 1.0):
                pred = simulate_hybrid(grid, dec, state, dynamic, static, weight, seed)
                search.append({"alpha": alpha, "delay_steps": delay, "weight": weight,
                               **metrics(y[dec], pred)})
    best = min(search, key=lambda r: r["RMSE"])
    alpha, delay, weight = best["alpha"], int(best["delay_steps"]), best["weight"]
    state = tank_state(grid, alpha, delay)
    dynamic_eval = Ridge(10.0).fit(hybrid_matrix(grid, pre_jan, y, state, True), y[pre_jan])
    static_eval = Ridge(10.0).fit(hybrid_matrix(grid, pre_jan, y, state, False), y[pre_jan])
    jan_seed = y.copy()
    jan_seed[jan] = np.nan
    jan_pred = simulate_hybrid(grid, jan, state, dynamic_eval, static_eval, weight, jan_seed)
    jan_metrics = metrics(y[jan], jan_pred)

    # Conditional multi-horizon validation on January; future operating inputs
    # are treated as known plans, while future NTU values are never exposed.
    horizon_errors: dict[int, list[tuple[float, float, float]]] = defaultdict(list)
    for origin in jan[::3]:
        steps = np.array([i for i in range(int(origin) + 1, min(int(origin) + 7, jan[-1] + 1))])
        if not len(steps):
            continue
        seed = y.copy()
        seed[steps] = np.nan
        pred = simulate_hybrid(grid, steps, state, dynamic_eval, static_eval, weight, seed)
        for h, (i, p) in enumerate(zip(steps, pred), 1):
            if math.isfinite(float(y[i])):
                horizon_errors[h].append((float(y[i]), float(p), float(y[int(origin)])))
    horizon_rows = []
    for h in range(1, 7):
        pairs = horizon_errors[h]
        yy = np.array([p[0] for p in pairs])
        pp = np.array([p[1] for p in pairs])
        persistence = np.array([p[2] for p in pairs])
        hybrid_m = metrics(yy, pp)
        baseline_m = metrics(yy, persistence)
        horizon_rows.append({
            "horizon_h": 2 * h,
            **hybrid_m,
            "persistence_RMSE": baseline_m["RMSE"],
            "persistence_MAE": baseline_m["MAE"],
            "persistence_R2": baseline_m["R2"],
            "rmse_improvement": baseline_m["RMSE"] - hybrid_m["RMSE"],
        })

    dynamic_final = Ridge(10.0).fit(
        hybrid_matrix(grid, through_jan, y, state, True), y[through_jan])
    static_final = Ridge(10.0).fit(
        hybrid_matrix(grid, through_jan, y, state, False), y[through_jan])
    feb_seed = y.copy()
    feb_seed[feb] = np.nan
    feb_pred = simulate_hybrid(grid, feb, state, dynamic_final, static_final, weight, feb_seed)
    q90 = float(np.quantile(np.abs(jan_pred - y[jan]), 0.90))
    feb_map = {int(i): float(p) for i, p in zip(feb, feb_pred)}

    specified = []
    for day in (1, 10, 20):
        day_start = datetime(2026, 2, day, 7)
        for hour_offset in range(13):
            ts = day_start + timedelta(hours=hour_offset)
            if hour_offset % 2 == 0:
                p = feb_map[grid.times.index(ts)]
                supported = "原始2小时网格"
            else:
                left = feb_map[grid.times.index(ts - timedelta(hours=1))]
                right = feb_map[grid.times.index(ts + timedelta(hours=1))]
                p, supported = (left + right) / 2, "连续状态线性插值"
            specified.append({"operational_day": f"2026-02-{day:02d}", "timestamp": ts,
                              "prediction": p, "lower90": max(0.0, p - q90),
                              "upper90": p + q90, "support": supported})

    # Local sensitivity: perturb raw-water NTU or alum for 6 hours.  The Q2
    # process model propagates the perturbation into FILT.NTU before Q3 runs.
    def simulate_filter(local_grid: Grid) -> np.ndarray:
        work_values = {k: v.copy() for k, v in local_grid.values.items()}
        work_grid = Grid(local_grid.times, work_values, local_grid.source_present)
        work = work_grid.values["FILT_NTU"]
        for idx in feb:
            xrow = matrix(work_grid, [int(idx)], q2["specs"])
            work[int(idx)] = float(q2["model"].predict(xrow)[0])
        return work.copy()

    base_filter_model = simulate_filter(grid)
    sensitivity = []
    for day in (1, 10, 20):
        start_i = grid.times.index(datetime(2026, 2, day, 7))
        window = np.arange(start_i, start_i + 3)
        eval_window = np.arange(start_i, start_i + 7)
        for scenario, column, multiplier in [
            ("原水浊度突增50%（6小时）", "RW_NTU", 1.50),
            ("矾投加量增加10%（6小时）", "ALUM", 1.10),
            ("矾投加量减少10%（6小时）", "ALUM", 0.90),
        ]:
            alt_values = {k: v.copy() for k, v in grid.values.items()}
            alt_values[column][window] *= multiplier
            alt_grid = Grid(grid.times, alt_values, grid.source_present)
            alt_filter_model = simulate_filter(alt_grid)
            observed_filter = filled(grid.values["FILT_NTU"])
            alt_values["FILT_NTU"][feb] = (
                observed_filter[feb] + alt_filter_model[feb] - base_filter_model[feb])
            alt_grid = Grid(grid.times, alt_values, grid.source_present)
            alt_state = tank_state(alt_grid, alpha, delay)
            alt_seed = y.copy()
            alt_seed[feb] = np.nan
            alt_pred = simulate_hybrid(
                alt_grid, feb, alt_state, dynamic_final, static_final, weight, alt_seed)
            alt_map = {int(i): float(p) for i, p in zip(feb, alt_pred)}
            delta = np.array([alt_map[int(i)] - feb_map[int(i)] for i in eval_window])
            sensitivity.append({
                "operational_day": f"2026-02-{day:02d}", "scenario": scenario,
                "mean_change_12h": float(delta.mean()), "max_abs_change_12h": float(np.max(np.abs(delta))),
                "peak_signed_change_12h": float(delta[np.argmax(np.abs(delta))]),
            })

    tau = -2.0 / math.log(alpha)
    dynamic_names = [f"出厂NTU_lag{lag * 2}h" for lag in Y_LAGS] + HYBRID_EXOG_NAMES
    coefficients = [{"feature": n, "standardized_coefficient": float(b)}
                    for n, b in zip(dynamic_names, dynamic_final.beta)]
    coefficients.sort(key=lambda r: abs(r["standardized_coefficient"]), reverse=True)
    return {
        "search_best": best, "alpha": alpha, "delay_steps": delay,
        "transport_delay_h": 2 * delay, "tank_time_constant_h": tau,
        "equivalent_mean_residence_h": 2 * delay + tau, "dynamic_weight": weight,
        "jan_open_loop": jan_metrics, "horizons": horizon_rows,
        "interval_abs_error_q90": q90, "feb_indices": feb,
        "feb_predictions": feb_pred, "specified_rows": specified,
        "sensitivity": sensitivity, "coefficients": coefficients,
        "jan_predictions": jan_pred, "jan_indices": jan,
    }


RISK_ORDER = {"安全": 0, "低风险": 1, "中风险": 2, "高风险": 3}


