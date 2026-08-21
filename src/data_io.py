from __future__ import annotations

import csv
import math
import re
import sys
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Sequence

import xlrd

from core import COLS, DATA_2025, DATA_2026, HEADER_MAP, MONTHS_2025, PROJECT, Row

def norm_header(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "").strip().upper())


def as_float(value: Any) -> float:
    if value is None:
        return math.nan
    if isinstance(value, (int, float)):
        return float(value) if math.isfinite(float(value)) else math.nan
    text = str(value).strip().replace(",", "")
    if not text or text in {"-", "--", "N/A", "NA"}:
        return math.nan
    try:
        return float(text)
    except ValueError:
        return math.nan


def norm_time(value: Any) -> int | None:
    """Return hour for the 2-hour operational grid, or None."""
    text = str(value).strip()
    if not text:
        return None
    if text.endswith(".0"):
        text = text[:-2]
    text = re.sub(r"\D", "", text).zfill(4)
    if len(text) != 4:
        return None
    hh, mm = int(text[:2]), int(text[2:])
    if mm != 0 or hh not in {1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23}:
        return None
    return hh


def xlsx_rows(path: Path) -> list[list[Any]]:
    """Small OOXML reader; preserves empty columns and shared strings."""
    sys.path.insert(0, str(PROJECT))
    from inspect_xlsx import read_workbook  # local, dependency-free reader

    sheets = read_workbook(path)
    if not sheets:
        return []
    return sheets[0][1]


def unique_headers(headers: Sequence[Any]) -> dict[int, str]:
    """Map sheet columns to canonical fields, disambiguating PH/NTU/CLR."""
    mapping: dict[int, str] = {}
    simple_seen: Counter[str] = Counter()
    for j, raw in enumerate(headers):
        h = norm_header(raw)
        if h in {"DATE", "DATA", "TIME", "TIME ", ""}:
            continue
        if h in {"PH", "NTU", "CLR"}:
            simple_seen[h] += 1
        canonical = HEADER_MAP.get(h)
        if canonical:
            mapping[j] = canonical
    return mapping


def make_values(row: Sequence[Any], mapping: dict[int, str]) -> dict[str, Any]:
    values: dict[str, Any] = {c: math.nan for c in COLS if c != "REMARKS"}
    values["REMARKS"] = ""
    for j, canonical in mapping.items():
        raw = row[j] if j < len(row) else ""
        if canonical == "REMARKS":
            values[canonical] = str(raw or "").strip()
        else:
            values[canonical] = as_float(raw)
    return values


def parse_2025(path: Path, month: int) -> tuple[list[Row], dict[str, Any]]:
    raw = xlsx_rows(path)
    if not raw:
        return [], {"file": path.name, "valid_rows": 0}
    headers = raw[0]
    mapping = unique_headers(headers)
    time_col = next((j for j, h in enumerate(headers) if norm_header(h) == "TIME"), 1)
    date_col = next((j for j, h in enumerate(headers) if norm_header(h) in {"DATE", "DATA"}), 0)

    parsed: list[tuple[Any, int, Sequence[Any], int]] = []
    for line_no, row in enumerate(raw[1:], 2):
        hour = norm_time(row[time_col] if time_col < len(row) else "")
        if hour is None:
            continue
        raw_date = row[date_col] if date_col < len(row) else ""
        parsed.append((raw_date, hour, row, line_no))

    # Workbook dates are unreliable (e.g. 2 Jan entered as US-style 2/1 and
    # stored as 1 Feb).  The record order and repeated DATE blocks are stable.
    # Increment the operational day whenever a 07:00 row starts a new block.
    rows: list[Row] = []
    op_index = 0
    prev_hour: int | None = None
    for raw_date, hour, raw_row, _ in parsed:
        if hour == 7 or (prev_hour is not None and prev_hour == 5):
            op_index += 1
        if op_index == 0:
            op_index = 1
        base = datetime(2025, month, 1) + timedelta(days=op_index - 1)
        calendar = base + (timedelta(days=1) if hour < 7 else timedelta())
        timestamp = calendar.replace(hour=hour)
        values = make_values(raw_row, mapping)
        rows.append(Row(timestamp, values, path.name, base.date().isoformat()))
        prev_hour = hour

    return rows, {
        "file": path.name,
        "valid_rows": len(rows),
        "operational_days": op_index,
        "mapped_columns": sorted(set(mapping.values())),
    }


def parse_2026(path: Path, year: int, month: int) -> tuple[list[Row], dict[str, Any]]:
    book = xlrd.open_workbook(path)
    rows: list[Row] = []
    sheets_meta = []
    for sheet_index, sheet in enumerate(book.sheets()):
        if sheet.nrows < 2:
            continue
        headers = [sheet.cell_value(0, j) for j in range(sheet.ncols)]
        mapping = unique_headers(headers)
        time_col = next((j for j, h in enumerate(headers) if norm_header(h) == "TIME"), 0)
        m = re.search(r"(\d{1,2})", sheet.name)
        day = int(m.group(1)) if m else sheet_index + 1
        base = datetime(year, month, day)
        kept = 0
        for i in range(1, sheet.nrows):
            raw_row = [sheet.cell_value(i, j) for j in range(sheet.ncols)]
            hour = norm_time(raw_row[time_col] if time_col < len(raw_row) else "")
            if hour is None:
                continue
            calendar = base + (timedelta(days=1) if hour < 7 else timedelta())
            timestamp = calendar.replace(hour=hour)
            values = make_values(raw_row, mapping)
            rows.append(Row(timestamp, values, path.name + ":" + sheet.name, base.date().isoformat()))
            kept += 1
        sheets_meta.append({"sheet": sheet.name.strip(), "day": day, "rows": kept})
    return rows, {
        "file": path.name,
        "valid_rows": len(rows),
        "operational_days": len(sheets_meta),
        "sheet_rows": sheets_meta,
    }


def load_all() -> tuple[list[Row], dict[str, Any]]:
    all_rows: list[Row] = []
    meta: list[dict[str, Any]] = []
    for label, month in MONTHS_2025.items():
        path = DATA_2025 / f"JBALB_{label}2025.xlsx"
        rows, info = parse_2025(path, month)
        all_rows.extend(rows)
        meta.append(info)
    for month in (1, 2, 3):
        path = DATA_2026 / f"2026-{month:02d}.xls"
        rows, info = parse_2026(path, 2026, month)
        all_rows.extend(rows)
        meta.append(info)

    all_rows.sort(key=lambda r: r.timestamp)
    duplicate_times = [t.isoformat() for t, n in Counter(r.timestamp for r in all_rows).items() if n > 1]
    # Deduplicate exact timestamps by retaining the row with the most numeric data.
    chosen: dict[datetime, Row] = {}
    for row in all_rows:
        quality = sum(math.isfinite(v) for k, v in row.values.items() if k != "REMARKS")
        incumbent = chosen.get(row.timestamp)
        incumbent_quality = -1 if incumbent is None else sum(
            math.isfinite(v) for k, v in incumbent.values.items() if k != "REMARKS"
        )
        if quality > incumbent_quality:
            chosen[row.timestamp] = row
    rows = sorted(chosen.values(), key=lambda r: r.timestamp)

    expected = []
    t = rows[0].timestamp if rows else datetime(2025, 1, 1, 7)
    end = rows[-1].timestamp if rows else t
    while t <= end:
        expected.append(t)
        t += timedelta(hours=2)
    have = {r.timestamp for r in rows}
    gaps = [t.isoformat(sep=" ") for t in expected if t not in have]
    summary = {
        "files": meta,
        "rows_before_dedup": len(all_rows),
        "rows": len(rows),
        "start": rows[0].timestamp.isoformat(sep=" ") if rows else None,
        "end": rows[-1].timestamp.isoformat(sep=" ") if rows else None,
        "duplicate_timestamps": duplicate_times,
        "missing_grid_timestamps": gaps,
        "field_counts": {
            c: sum(math.isfinite(r.values[c]) for r in rows) for c in COLS if c != "REMARKS"
        },
    }
    return rows, summary


def write_clean_csv(rows: Sequence[Row], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["timestamp", "operational_day", "source", *COLS])
        for r in rows:
            vals = []
            for c in COLS:
                v = r.values[c]
                if c == "REMARKS":
                    vals.append(v)
                else:
                    vals.append("" if not math.isfinite(v) else f"{v:.10g}")
            writer.writerow([r.timestamp.isoformat(sep=" "), r.operational_day, r.source, *vals])


