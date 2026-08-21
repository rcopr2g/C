from __future__ import annotations

from collections import Counter
from datetime import datetime, timedelta
from typing import Any, Sequence

import numpy as np

from core import Grid

def risk_level(max_excess: float, longest_h: float) -> str:
    if max_excess <= 0:
        return "安全"
    if max_excess <= 0.20 and longest_h <= 4:
        return "低风险"
    if max_excess <= 0.50 and longest_h <= 8:
        return "中风险"
    return "高风险"


def daily_risk(values: Sequence[float]) -> dict[str, Any]:
    arr = np.asarray(values, float)
    over = arr > 1.0
    longest = current = 0
    for flag in over:
        current = current + 1 if flag else 0
        longest = max(longest, current)
    maximum = float(np.nanmax(arr))
    excess = max(0.0, maximum - 1.0)
    return {"max_ntu": maximum, "max_excess": excess,
            "exceedance_count": int(over.sum()), "total_exceedance_h": int(over.sum()) * 2,
            "longest_exceedance_h": longest * 2, "risk": risk_level(excess, longest * 2)}


def q4_analysis(grid: Grid, q3: dict[str, Any]) -> dict[str, Any]:
    feb_map = {int(i): float(p) for i, p in zip(q3["feb_indices"], q3["feb_predictions"])}
    q = q3["interval_abs_error_q90"]
    rows = []
    start_date, end_date = datetime(2026, 1, 1), datetime(2026, 4, 1)
    day = start_date
    while day < end_date:
        indices = [grid.times.index(day.replace(hour=7) + timedelta(hours=2 * k)) for k in range(12)]
        if day.month == 2:
            vals = [feb_map[i] for i in indices]
            upper = [v + q for v in vals]
            source = "混合模型预测"
        else:
            vals = [float(grid.values["NTU"][i]) for i in indices]
            upper, source = vals, "监测实测"
        base, conservative = daily_risk(vals), daily_risk(upper)
        rows.append({"date": day.date().isoformat(), "source": source, **base,
                     "conservative_risk90": conservative["risk"]})
        day += timedelta(days=1)
    counts = Counter(r["risk"] for r in rows)
    proportions = [{"risk": level, "days": counts[level],
                    "proportion": counts[level] / len(rows)}
                   for level in ("安全", "低风险", "中风险", "高风险")]
    march = [r for r in rows if r["date"].startswith("2026-03")]
    return {"daily": rows, "march": march, "proportions": proportions,
            "rules": [
                {"risk": "安全", "criterion": "最大NTU≤1"},
                {"risk": "低风险", "criterion": "0<最大超标幅度≤0.20 且最长连续超标≤4h"},
                {"risk": "中风险", "criterion": "未达高风险，且最大超标幅度≤0.50、最长连续超标≤8h"},
                {"risk": "高风险", "criterion": "最大超标幅度>0.50 或最长连续超标>8h"},
            ]}


