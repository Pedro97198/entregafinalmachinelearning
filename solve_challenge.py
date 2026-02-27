#!/usr/bin/env python3
"""Genera predicciones para el reto de bicicletas (horizonte 3 horas)."""

from __future__ import annotations

import csv
import math
from collections import defaultdict
from pathlib import Path
from typing import DefaultDict, Dict, Iterable, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parent
TRAIN_FILE = ROOT / "trainingStations.csv"
DEPLOY_FILE = ROOT / "deployStations.csv"
TEST_FILE = ROOT / "testStations.csv"
SAMPLE_FILE = ROOT / "sample_submission_with_zeros.csv"
OUTPUT_FILE = ROOT / "submission.csv"

FEATURE_COLUMNS = [
    "bikes_3h_ago",
    "full_profile_bikes",
    "short_profile_bikes",
    "full_profile_3h_diff_bikes",
    "short_profile_3h_diff_bikes",
    "temperature.C",
    "relHumidity.HR",
    "windMeanSpeed.m.s",
    "precipitation.l.m2",
    "isHoliday",
    "numDocks",
]

Row = Dict[str, str]


def load_csv(path: Path) -> List[Row]:
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def to_float(value: str) -> Optional[float]:
    text = (value or "").strip()
    return float(text) if text else None


def compute_feature_means(rows: Iterable[Row], columns: Sequence[str]) -> Dict[str, float]:
    totals: DefaultDict[str, float] = defaultdict(float)
    counts: DefaultDict[str, int] = defaultdict(int)
    for row in rows:
        for col in columns:
            val = to_float(row[col])
            if val is not None:
                totals[col] += val
                counts[col] += 1
    return {col: (totals[col] / counts[col] if counts[col] else 0.0) for col in columns}


def build_feature_vector(row: Row, means: Dict[str, float]) -> List[float]:
    hour = int(float(row["hour"]))
    angle = 2.0 * math.pi * hour / 24.0
    weekday = int(float(row["weekhour"])) // 24
    weekangle = 2.0 * math.pi * weekday / 7.0

    x = [1.0]
    for col in FEATURE_COLUMNS:
        value = to_float(row[col])
        x.append(value if value is not None else means[col])
    x.extend([math.sin(angle), math.cos(angle), math.sin(weekangle), math.cos(weekangle)])
    return x


def solve_linear_system(matrix: List[List[float]], target: List[float]) -> List[float]:
    n = len(target)
    aug = [row[:] + [target[i]] for i, row in enumerate(matrix)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if abs(aug[pivot][col]) < 1e-12:
            continue
        aug[col], aug[pivot] = aug[pivot], aug[col]

        piv = aug[col][col]
        for j in range(col, n + 1):
            aug[col][j] /= piv

        for r in range(n):
            if r == col:
                continue
            factor = aug[r][col]
            if factor == 0.0:
                continue
            for j in range(col, n + 1):
                aug[r][j] -= factor * aug[col][j]
    return [aug[i][n] for i in range(n)]


def fit_ridge(rows: Sequence[Row], means: Dict[str, float], alpha: float = 0.8) -> List[float]:
    dim = 1 + len(FEATURE_COLUMNS) + 4
    xtx = [[0.0] * dim for _ in range(dim)]
    xty = [0.0] * dim

    for row in rows:
        x = build_feature_vector(row, means)
        y = float(row["bikes"])
        for i in range(dim):
            xi = x[i]
            xty[i] += xi * y
            for j in range(dim):
                xtx[i][j] += xi * x[j]

    for i in range(1, dim):
        xtx[i][i] += alpha
    return solve_linear_system(xtx, xty)


def clip_to_capacity(row: Row, prediction: float) -> float:
    num_docks = to_float(row["numDocks"]) or 0.0
    return max(0.0, min(num_docks, prediction))


def predict_linear(row: Row, coeffs: Sequence[float], means: Dict[str, float]) -> float:
    return sum(c * v for c, v in zip(coeffs, build_feature_vector(row, means)))


def mae(rows: Sequence[Row], preds: Sequence[float]) -> float:
    return sum(abs(float(r["bikes"]) - p) for r, p in zip(rows, preds)) / len(rows)


def train_station_models(rows: Sequence[Row], means: Dict[str, float]) -> Dict[str, Dict[str, object]]:
    by_station: DefaultDict[str, List[Row]] = defaultdict(list)
    for row in rows:
        by_station[row["station"]].append(row)

    models: Dict[str, Dict[str, object]] = {}
    for station, station_rows in by_station.items():
        coeffs = fit_ridge(station_rows, means, alpha=1.2)

        weekhour_values: DefaultDict[int, List[float]] = defaultdict(list)
        for row in station_rows:
            weekhour_values[int(float(row["weekhour"]))].append(float(row["bikes"]))
        weekhour_mean = {k: sum(v) / len(v) for k, v in weekhour_values.items()}

        models[station] = {
            "coeffs": coeffs,
            "weekhour_mean": weekhour_mean,
        }
    return models


def blended_station_prediction(
    row: Row,
    model: Dict[str, object],
    means: Dict[str, float],
    weekhour_weight: float = 0.6,
) -> float:
    linear_pred = predict_linear(row, model["coeffs"], means)
    weekhour = int(float(row["weekhour"]))
    weekhour_mean = model["weekhour_mean"]

    if weekhour in weekhour_mean:
        pred = (1.0 - weekhour_weight) * linear_pred + weekhour_weight * weekhour_mean[weekhour]
    else:
        pred = linear_pred
    return clip_to_capacity(row, pred)


def load_sample_ids(path: Path) -> List[str]:
    with path.open(newline="", encoding="utf-8") as fh:
        return [row["Id"] for row in csv.DictReader(fh)]


def write_submission(ids: Sequence[str], predictions: Dict[str, float], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["Id", "bikes"])
        for sample_id in ids:
            writer.writerow([sample_id, round(predictions[sample_id], 6)])


def main() -> None:
    training_rows = load_csv(TRAIN_FILE)
    deploy_rows = load_csv(DEPLOY_FILE)
    test_rows = load_csv(TEST_FILE)

    all_labeled = training_rows + deploy_rows
    means = compute_feature_means(all_labeled, FEATURE_COLUMNS)

    # Modelo global para fallback y validación.
    global_model = fit_ridge(training_rows, means, alpha=0.8)
    deploy_preds_global = [
        clip_to_capacity(row, predict_linear(row, global_model, means)) for row in deploy_rows
    ]
    print(f"MAE deploy con modelo global (training -> deploy): {mae(deploy_rows, deploy_preds_global):.4f}")

    # Modelo específico por estación (entrenado con deploy, útil porque test contiene esas mismas estaciones).
    station_models = train_station_models(deploy_rows, means)

    # Backtest temporal simple dentro de deploy para monitorizar robustez de la mezcla.
    by_station: DefaultDict[str, List[Row]] = defaultdict(list)
    for row in deploy_rows:
        by_station[row["station"]].append(row)

    backtest_errors: List[float] = []
    for station, rows in by_station.items():
        rows_sorted = sorted(rows, key=lambda r: float(r["timestamp"]))
        split = int(len(rows_sorted) * 0.7)
        if split < 50:
            continue
        hist, holdout = rows_sorted[:split], rows_sorted[split:]
        hist_models = train_station_models(hist, means)
        model = hist_models[station]
        preds = [blended_station_prediction(r, model, means, weekhour_weight=0.6) for r in holdout]
        backtest_errors.append(mae(holdout, preds))

    if backtest_errors:
        print(
            "MAE backtest temporal medio (modelos por estación): "
            f"{sum(backtest_errors) / len(backtest_errors):.4f}"
        )

    predictions_by_id: Dict[str, float] = {}
    for row in test_rows:
        station = row["station"]
        if station in station_models:
            pred = blended_station_prediction(row, station_models[station], means, weekhour_weight=0.6)
        else:
            pred = clip_to_capacity(row, predict_linear(row, global_model, means))
        predictions_by_id[row["Id"]] = pred

    sample_ids = load_sample_ids(SAMPLE_FILE)
    write_submission(sample_ids, predictions_by_id, OUTPUT_FILE)
    print(f"Fichero generado: {OUTPUT_FILE.name} ({len(sample_ids)} filas)")


if __name__ == "__main__":
    main()
