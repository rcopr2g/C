from __future__ import annotations

import csv
import json
import math
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence
from collections import Counter

import numpy as np
import xlsxwriter

from core import Grid, OUT, between

def csv_dicts(path: Path, rows: Sequence[dict[str, Any]], keys: Sequence[str]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(keys))
        writer.writeheader()
        for row in rows:
            out = dict(row)
            for key, value in out.items():
                if isinstance(value, datetime):
                    out[key] = value.isoformat(sep=" ")
            writer.writerow({k: out.get(k, "") for k in keys})


def write_table(ws: Any, rows: Sequence[dict[str, Any]],
                columns: Sequence[tuple[str, str]], formats: dict[str, Any]) -> None:
    header = formats["header"]
    for j, (_, label) in enumerate(columns):
        ws.write(0, j, label, header)
    for i, row in enumerate(rows, 1):
        for j, (key, _) in enumerate(columns):
            value = row.get(key, "")
            if isinstance(value, datetime):
                ws.write_datetime(i, j, value, formats["datetime"])
            elif isinstance(value, float) and math.isfinite(value):
                ws.write_number(i, j, value, formats["number"])
            else:
                ws.write(i, j, value)
    if rows:
        ws.autofilter(0, 0, len(rows), len(columns) - 1)
    ws.freeze_panes(1, 0)
    for j, (key, label) in enumerate(columns):
        width = max(len(label) * 1.8, 13)
        if key in {"feature", "criterion", "scenario"}:
            width = 34
        if key in {"timestamp", "date", "operational_day"}:
            width = 20
        ws.set_column(j, j, width)


def write_workbook(path: Path, audit: dict[str, Any], q1: dict[str, Any],
                   q2: dict[str, Any], q3: dict[str, Any], q4: dict[str, Any]) -> None:
    book = xlsxwriter.Workbook(path)
    formats = {
        "header": book.add_format({"bold": True, "bg_color": "#1F4E78",
                                   "font_color": "white", "border": 1}),
        "number": book.add_format({"num_format": "0.0000"}),
        "datetime": book.add_format({"num_format": "yyyy-mm-dd hh:mm"}),
        "title": book.add_format({"bold": True, "font_size": 16, "font_color": "#1F4E78"}),
        "wrap": book.add_format({"text_wrap": True, "valign": "top"}),
    }
    readme = book.add_worksheet("说明")
    readme.set_column(0, 0, 24)
    readme.set_column(1, 1, 100)
    readme.write("A1", "选题C计算结果", formats["title"])
    notes = [
        ("目标", "第二处 NTU，即清水/处理后水浊度；国标阈值固定为 1 NTU。"),
        ("时间", "运行日从07:00到次日05:00；时间戳列是校正后的自然时间。"),
        ("验证", "参数先在2025-12选择，再用2026-01外部验证；2026-02目标整段缺失，只作盲预测。"),
        ("区间", "90%经验区间由2026-01外部验证绝对误差的90%分位数校准。"),
        ("1小时输出", "原始数据每2小时一次；偶数中间小时由连续状态插值，不当作实测分辨率。"),
        ("复现", "运行：PYTHONPATH=../.tools python3 src/analyze_topic_c.py"),
    ]
    for i, (key, value) in enumerate(notes, 2):
        readme.write(i, 0, key, formats["header"])
        readme.write(i, 1, value, formats["wrap"])

    sheets = [
        ("Q1指定日期", q1["specified_rows"],
         [("operational_day", "运行日"), ("timestamp", "自然时间"),
          ("prediction", "集成预测NTU"), ("lower90", "90%下界"), ("upper90", "90%上界"),
          ("ridge", "分布滞后回归"), ("knn", "K近邻")]),
        ("Q1模型比较", q1["comparison"],
         [("model", "模型"), ("n", "样本数"), ("RMSE", "RMSE"), ("MAE", "MAE"), ("R2", "R²")]),
        ("Q1主要因素", q1["importance"],
         [("factor", "因素"), ("rmse_increase", "块置换RMSE增量"),
          ("direction", "累计方向"), ("standardized_effect", "累计标准化效应")]),
        ("Q1完整系数", q1["coefficients"],
         [("feature", "特征"), ("standardized_coefficient", "标准化系数"),
          ("raw_coefficient", "原尺度系数")]),
        ("Q2时滞参数", q2["lags"],
         [("variable", "输入变量"), ("peak_lag_h", "峰值时滞(h)"),
          ("effective_lag_h", "有效时滞(h)"), ("lag_ci90_low", "时滞90%下界"),
          ("lag_ci90_high", "时滞90%上界"), ("direction", "累计方向"),
          ("cumulative_standardized_effect", "累计标准化效应"),
          ("effect_ci90_low", "效应90%下界"), ("effect_ci90_high", "效应90%上界")]),
        ("Q2验证", [q2["validation"]],
         [("n", "样本数"), ("RMSE", "RMSE"), ("MAE", "MAE"), ("R2", "R²")]),
        ("Q2完整系数", q2["coefficients"],
         [("feature", "特征"), ("standardized_coefficient", "标准化系数"),
          ("raw_coefficient", "原尺度系数")]),
        ("Q3指定时段", q3["specified_rows"],
         [("operational_day", "运行日"), ("timestamp", "时间"), ("prediction", "预测NTU"),
          ("lower90", "90%下界"), ("upper90", "90%上界"), ("support", "时间分辨率说明")]),
        ("Q3多步验证", q3["horizons"],
         [("horizon_h", "预测步长(h)"), ("n", "样本数"), ("RMSE", "RMSE"),
          ("MAE", "MAE"), ("R2", "R²"),
          ("persistence_RMSE", "持久性RMSE"),
          ("persistence_MAE", "持久性MAE"),
          ("persistence_R2", "持久性R²"),
          ("rmse_improvement", "相对持久性RMSE改善")]),
        ("Q3敏感性", q3["sensitivity"],
         [("operational_day", "运行日"), ("scenario", "情景"),
          ("mean_change_12h", "未来12h平均NTU变化"),
          ("max_abs_change_12h", "未来12h最大绝对变化"),
          ("peak_signed_change_12h", "峰值带符号变化")]),
        ("Q3模型系数", q3["coefficients"],
         [("feature", "特征"), ("standardized_coefficient", "标准化系数")]),
        ("Q4风险规则", q4["rules"], [("risk", "等级"), ("criterion", "判据")]),
        ("Q4每日分类", q4["daily"],
         [("date", "运行日"), ("source", "数据来源"), ("max_ntu", "日最大NTU"),
          ("max_excess", "最大超标幅度"), ("exceedance_count", "超标点数"),
          ("total_exceedance_h", "累计超标(h)"), ("longest_exceedance_h", "最长连续超标(h)"),
          ("risk", "风险等级"), ("conservative_risk90", "90%上界保守等级")]),
        ("Q4三月分类", q4["march"],
         [("date", "运行日"), ("max_ntu", "日最大NTU"), ("max_excess", "最大超标幅度"),
          ("total_exceedance_h", "累计超标(h)"), ("longest_exceedance_h", "最长连续超标(h)"),
          ("risk", "风险等级")]),
        ("Q4等级占比", q4["proportions"],
         [("risk", "风险等级"), ("days", "天数"), ("proportion", "占比")]),
    ]
    for name, rows, cols in sheets:
        write_table(book.add_worksheet(name), rows, cols, formats)

    audit_rows = [{"field": k, "valid_count": v, "missing_count": audit["rows"] - v}
                  for k, v in audit["field_counts"].items()]
    write_table(book.add_worksheet("数据审计"), audit_rows,
                [("field", "字段"), ("valid_count", "有效数"), ("missing_count", "缺失数")],
                formats)
    book.close()


def bar_svg(path: Path, title: str, labels: Sequence[str], values: Sequence[float]) -> None:
    width, height, left, top, bar_h = 900, 520, 220, 60, 30
    vals = np.asarray(values, float)
    scale = 600 / max(1e-9, float(np.max(np.abs(vals))))
    lines = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">',
             '<style>text{font-family:sans-serif;font-size:14px}.title{font-size:22px;font-weight:bold}</style>',
             f'<text x="20" y="30" class="title">{title}</text>']
    for i, (label, value) in enumerate(zip(labels, vals)):
        y = top + i * bar_h
        w = max(1, abs(float(value)) * scale)
        color = "#2F75B5" if value >= 0 else "#C00000"
        lines += [f'<text x="10" y="{y+17}">{label}</text>',
                  f'<rect x="{left}" y="{y}" width="{w}" height="20" fill="{color}"/>',
                  f'<text x="{left+w+6}" y="{y+16}">{value:.4f}</text>']
    lines.append("</svg>")
    path.write_text("\n".join(lines), encoding="utf-8")


def line_svg(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    width, height, left, bottom = 800, 440, 70, 370
    xs = [r["horizon_h"] for r in rows]
    ys = [r["RMSE"] for r in rows]
    ymin, ymax = 0.0, max(ys) * 1.15
    pts = []
    for x, y in zip(xs, ys):
        px = left + (x - 2) / 10 * 650
        py = bottom - (y - ymin) / max(1e-9, ymax - ymin) * 300
        pts.append((px, py))
    lines = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">',
             '<style>text{font-family:sans-serif;font-size:14px}.title{font-size:22px;font-weight:bold}</style>',
             '<text x="20" y="30" class="title">混合模型多步预测误差</text>',
             f'<line x1="{left}" y1="60" x2="{left}" y2="{bottom}" stroke="black"/>',
             f'<line x1="{left}" y1="{bottom}" x2="740" y2="{bottom}" stroke="black"/>',
             '<polyline fill="none" stroke="#2F75B5" stroke-width="3" points="' +
             " ".join(f"{x:.1f},{y:.1f}" for x, y in pts) + '"/>']
    for (px, py), x, y in zip(pts, xs, ys):
        lines += [f'<circle cx="{px}" cy="{py}" r="5" fill="#2F75B5"/>',
                  f'<text x="{px-8}" y="{bottom+24}">{x}</text>',
                  f'<text x="{px-18}" y="{py-10}">{y:.3f}</text>']
    lines += ['<text x="650" y="420">预测步长(h)</text>', "</svg>"]
    path.write_text("\n".join(lines), encoding="utf-8")


def serializable_summary(audit: dict[str, Any], q1: dict[str, Any],
                         q2: dict[str, Any], q3: dict[str, Any], q4: dict[str, Any]) -> dict[str, Any]:
    return {
        "data": audit,
        "q1": {"alpha": q1["alpha"], "ensemble_weight": q1["ensemble_weight"],
               "comparison": q1["comparison"], "importance": q1["importance"],
               "interval_abs_error_q90": q1["interval_abs_error_q90"],
               "specified_rows": [{**r, "timestamp": r["timestamp"].isoformat(sep=" ")}
                                  for r in q1["specified_rows"]]},
        "q2": {"alpha": q2["alpha"], "validation": q2["validation"], "lags": q2["lags"]},
        "q3": {"alpha": q3["alpha"], "transport_delay_h": q3["transport_delay_h"],
               "tank_time_constant_h": q3["tank_time_constant_h"],
               "equivalent_mean_residence_h": q3["equivalent_mean_residence_h"],
               "dynamic_weight": q3["dynamic_weight"], "jan_open_loop": q3["jan_open_loop"],
               "horizons": q3["horizons"], "sensitivity": q3["sensitivity"],
               "interval_abs_error_q90": q3["interval_abs_error_q90"],
               "specified_rows": [{**r, "timestamp": r["timestamp"].isoformat(sep=" ")}
                                  for r in q3["specified_rows"]]},
        "q4": q4,
    }


def verify_results(grid: Grid, audit: dict[str, Any], q1: dict[str, Any],
                   q2: dict[str, Any], q3: dict[str, Any],
                   q4: dict[str, Any]) -> dict[str, bool]:
    feb = between(grid, datetime(2026, 2, 1, 7), datetime(2026, 3, 1, 7))
    risk_counts = Counter(r["risk"] for r in q4["daily"])
    checks = {
        "clean_rows_5455": audit["rows"] == 5455,
        "regular_grid_5460": len(grid.times) == 5460,
        "exactly_five_missing_grid_points": int((~grid.source_present).sum()) == 5,
        "february_has_336_rows": len(feb) == 336,
        "february_target_fully_missing": int(np.isfinite(grid.values["NTU"][feb]).sum()) == 0,
        "q1_has_36_two_hour_predictions": len(q1["specified_rows"]) == 36,
        "q2_external_validation_has_372_targets": q2["validation"]["n"] == 372,
        "q3_has_six_validated_horizons": len(q3["horizons"]) == 6,
        "q3_has_39_hourly_predictions": len(q3["specified_rows"]) == 39,
        "q4_has_90_daily_rows": len(q4["daily"]) == 90,
        "q4_has_31_march_rows": len(q4["march"]) == 31,
        "q4_counts_match_report": risk_counts == Counter({
            "安全": 85, "低风险": 1, "中风险": 2, "高风险": 2}),
        "q4_proportions_sum_to_one": abs(sum(r["proportion"] for r in q4["proportions"]) - 1) < 1e-12,
        "all_q1_predictions_nonnegative_finite": all(
            math.isfinite(r["prediction"]) and r["prediction"] >= 0
            for r in q1["specified_rows"]),
        "all_q3_predictions_nonnegative_finite": all(
            math.isfinite(r["prediction"]) and r["prediction"] >= 0
            for r in q3["specified_rows"]),
    }
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise AssertionError("Verification failed: " + ", ".join(failed))
    return checks

