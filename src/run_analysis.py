from __future__ import annotations

import json

from core import OUT, make_grid
from data_io import load_all, write_clean_csv
from question1 import q1_analysis
from question2 import q2_analysis
from question3 import q3_analysis
from risk import q4_analysis
from reporting import (bar_svg, line_svg, serializable_summary, verify_results,
                       write_workbook, csv_dicts)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows, audit = load_all()
    write_clean_csv(rows, OUT / "clean_timeseries.csv")
    (OUT / "data_audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    grid = make_grid(rows)
    print("Fitting Question 1 models...", flush=True)
    q1 = q1_analysis(grid)
    print("Fitting Question 2 dynamic lag model...", flush=True)
    q2 = q2_analysis(grid)
    print("Fitting Question 3 hybrid state model...", flush=True)
    q3 = q3_analysis(grid, q2)
    print("Classifying Question 4 daily risk...", flush=True)
    q4 = q4_analysis(grid, q3)
    checks = verify_results(grid, audit, q1, q2, q3, q4)

    csv_dicts(OUT / "q1_predictions.csv", q1["specified_rows"],
              ["operational_day", "timestamp", "prediction", "lower90", "upper90", "ridge", "knn"])
    csv_dicts(OUT / "q3_predictions.csv", q3["specified_rows"],
              ["operational_day", "timestamp", "prediction", "lower90", "upper90", "support"])
    csv_dicts(OUT / "q4_march_risk.csv", q4["march"],
              ["date", "source", "max_ntu", "max_excess", "exceedance_count",
               "total_exceedance_h", "longest_exceedance_h", "risk"])
    write_workbook(OUT / "predictions_and_risk.xlsx", audit, q1, q2, q3, q4)
    bar_svg(OUT / "q1_importance.svg", "问题1：因素块置换重要性",
            [r["factor"] for r in q1["importance"]],
            [r["rmse_increase"] for r in q1["importance"]])
    bar_svg(OUT / "q2_lags.svg", "问题2：输入变量有效时滞（小时）",
            [r["variable"] for r in q2["lags"]],
            [r["effective_lag_h"] for r in q2["lags"]])
    line_svg(OUT / "q3_horizon_rmse.svg", q3["horizons"])
    result = serializable_summary(audit, q1, q2, q3, q4)
    (OUT / "model_summary.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (OUT / "verification.json").write_text(
        json.dumps(checks, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Verification passed: {sum(checks.values())}/{len(checks)} checks", flush=True)
    print(json.dumps({"q1": q1["comparison"], "q2": q2["validation"],
                      "q3": q3["jan_open_loop"], "q4": q4["proportions"]},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
